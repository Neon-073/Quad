"""Hard training examples that stop the models from learning "keyword -> label" shortcuts.

    python -m src.make_hard            # appends/refreshes the 'hard_*' rows in data/train.csv (idempotent)

Three families (all synthetic, seeded):
  1. LANDMARK    an issue next to a place whose name looks like another department
                 ("potholes in front of the hospital" is roads, not health).
  2. NEGATED     danger words that are denied or used in a request ("no danger, just inconvenient").
                 Urgency follows the issue, not the word.
  3. NO KEYWORD  genuinely urgent petitions that contain none of our danger words (a patient on a machine without
                 power, students falling into a pit). Urgency is high because of the situation.

The hand-written probe set data/test_adversarial.csv is written separately and never used for training.
Tamil, Hindi and Tanglish lines are first drafts: a native speaker should review them.
"""
import csv
import random
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
LANGS = ["en", "ta", "hi", "tanglish"]

# place name per language, and the department that place name misleadingly resembles
LANDMARKS = {
    "hospital": ("the government hospital", "அரசு மருத்துவமனை", "सरकारी अस्पताल", "hospital"),
    "police": ("the police station", "போலீஸ் நிலையம்", "पुलिस थाने", "police station"),
    "tank": ("the water tank", "தண்ணீர் தொட்டி", "पानी की टंकी", "thanni tank"),
    "clinic": ("the clinic", "கிளினிக்", "क्लिनिक", "clinic"),
    "school": ("the school", "பள்ளி", "स्कूल", "school"),
    "temple": ("the temple", "கோயில்", "मंदिर", "temple"),
    "bus": ("the bus stand", "பேருந்து நிலையம்", "बस स्टैंड", "bus stand"),
    "ebo": ("the electricity board office", "மின்வாரிய அலுவலகம்", "बिजली विभाग के दफ्तर", "EB office"),
}
# (department, urgency, en, ta, hi, tanglish) with a {lm} slot
LANDMARK_ISSUES = [
    ("roads", "mid", "There are deep potholes on the road in front of {lm}.",
     "{lm} முன்னால் உள்ள சாலையில் பெரிய பள்ளங்கள் உள்ளன.", "{lm} के सामने की सड़क पर गहरे गड्ढे हैं।",
     "{lm} munnadi irukkura road la romba kuzhi irukku."),
    ("sanitation", "mid", "Garbage is dumped beside {lm} and nobody clears it.",
     "{lm} அருகே குப்பை கொட்டப்பட்டு யாரும் அள்ளவில்லை.", "{lm} के पास कचरा पड़ा है और कोई नहीं उठा रहा।",
     "{lm} pakkathula kuppai kuvinju irukku, yaarum edukkala."),
    ("electricity", "mid", "The street light close to {lm} has stopped working.",
     "{lm} அருகே உள்ள தெருவிளக்கு எரியவில்லை.", "{lm} के पास की स्ट्रीट लाइट बंद हो गई है।",
     "{lm} pakkathula street light eriyala."),
    ("water", "mid", "The public tap beside {lm} has not been giving water.",
     "{lm} அருகில் உள்ள பொதுக் குழாயில் தண்ணீர் வரவில்லை.", "{lm} के पास के सार्वजनिक नल में पानी नहीं आ रहा।",
     "{lm} pakkathula public tap la thanni varala."),
    ("police", "low", "Drunk men make noise outside {lm} every night.",
     "{lm} வெளியே தினமும் இரவில் குடிகாரர்கள் சத்தம் போடுகிறார்கள்.", "{lm} के बाहर हर रात शराबी शोर मचाते हैं।",
     "{lm} veliya daily night kudikaararga sathama poduraanga."),
]
# which landmark names resemble which department (pairs where the trap is real)
TRAPS = {"hospital": "health", "clinic": "health", "police": "police", "tank": "water", "ebo": "electricity",
         "school": None, "temple": None, "bus": None}

# base problems for the NEGATED family: (department, urgency, en, ta, hi, tanglish)
NEG_BASE = [
    ("electricity", "mid", "The street light on {street} has been off since yesterday.",
     "{street} தெருவிளக்கு நேற்றிலிருந்து எரியவில்லை.", "{street} की स्ट्रीट लाइट कल से बंद है।",
     "{street} la street light nethu irundhu eriyala."),
    ("roads", "mid", "There is a big pothole on {street}.",
     "{street} சாலையில் பெரிய பள்ளம் உள்ளது.", "{street} पर एक बड़ा गड्ढा है।",
     "{street} road la periya kuzhi irukku."),
    ("sanitation", "mid", "Garbage on {street} has not been collected for two days.",
     "{street} பகுதியில் இரண்டு நாட்களாக குப்பை அள்ளப்படவில்லை.", "{street} में दो दिन से कचरा नहीं उठा।",
     "{street} la rendu naala kuppai edukkala."),
    ("water", "low", "Water pressure on {street} is low in the mornings.",
     "{street} பகுதியில் காலையில் தண்ணீர் அழுத்தம் குறைவாக உள்ளது.", "{street} में सुबह पानी का दबाव कम रहता है।",
     "{street} la kaalaila thanni pressure kammiya varudhu."),
    ("police", "low", "Loud music plays on {street} till late at night.",
     "{street} பகுதியில் இரவு தாமதம் வரை சத்தமாக இசை ஒலிக்கிறது.", "{street} में देर रात तक तेज़ संगीत बजता है।",
     "{street} la night late varaikkum sathama music poduraanga."),
    ("sanitation", "low", "Please place a dustbin at the corner of {street}.",
     "{street} முனையில் ஒரு குப்பைத் தொட்டி வைக்க வேண்டுகிறேன்.", "{street} के कोने पर एक डस्टबिन लगवाइए।",
     "{street} corner la oru dustbin vaikka venum."),
]
NEG_TAILS = [  # (en, ta, hi, tanglish)
    ("It is not dangerous, only inconvenient.", "இது ஆபத்தானது அல்ல, சிரமம் மட்டுமே.", "यह खतरनाक नहीं है, बस परेशानी है।", "Aabathu illa, summa kashtam dhaan."),
    ("Nothing serious and no emergency, please look into it.", "பெரிய பிரச்சனை இல்லை, அவசரமும் இல்லை, பார்க்கவும்.", "कुछ गंभीर नहीं है, कोई आपात स्थिति नहीं, कृपया देखें।", "Serious illa, emergency um illa, paarunga."),
    ("No risk to anyone, just wanted to report it.", "யாருக்கும் ஆபத்து இல்லை, தெரிவிக்கவே எழுதுகிறேன்.", "किसी को खतरा नहीं है, बस सूचना देनी थी।", "Yaarukkum bayam illa, solla thaan ezhudhuren."),
]
# health-camp style requests that talk about illnesses without being an outbreak: (en, ta, hi, tanglish)
CAMPS = [
    ("Please organise a free blood pressure check-up camp for senior residents of {street}.",
     "{street} மூத்த குடிமக்களுக்கு இலவச இரத்த அழுத்த பரிசோதனை முகாம் நடத்த வேண்டுகிறேன்.",
     "{street} के बुजुर्गों के लिए मुफ्त रक्तचाप जांच शिविर लगाने का अनुरोध है।",
     "{street} la periyavangalukku free BP check-up camp vechchaa nalla irukkum."),
    ("We request a vaccination camp near {street}, no hurry.",
     "{street} அருகே தடுப்பூசி முகாம் நடத்த கேட்டுக்கொள்கிறோம், அவசரம் இல்லை.",
     "{street} के पास टीकाकरण शिविर लगाने का अनुरोध है, कोई जल्दी नहीं।",
     "{street} pakkathula vaccine camp vechchaa nalla irukkum, arasaram illa."),
    ("A diabetes screening camp in our colony on {street} would help many families.",
     "{street} காலனியில் சர்க்கரை நோய் பரிசோதனை முகாம் நடத்தினால் பலருக்கு உதவும்.",
     "{street} कॉलोनी में मधुमेह जांच शिविर लगे तो कई परिवारों को मदद मिलेगी।",
     "{street} colony la sugar test camp vechchaa niraiya per ku usefula irukkum."),
]

# short outages measured in minutes or hours are not "4+ days": (department, urgency, unit index words per language, template per language)
SHORT = [
    ("electricity", "mid", "There was no electricity on {street} for {n} hours yesterday.",
     "{street} பகுதியில் நேற்று {n} மணி நேரம் மின்சாரம் இல்லை.", "{street} में कल {n} घंटे बिजली नहीं थी।",
     "{street} la nethu {n} mani neram current illa."),
    ("water", "low", "Water stopped for {n} minutes on {street} this morning, please check the valve.",
     "இன்று காலை {street} இல் {n} நிமிடம் தண்ணீர் நின்றது, வால்வை பார்க்கவும்.", "आज सुबह {street} में {n} मिनट पानी बंद रहा, वाल्व देख लीजिए।",
     "Indru kaalai {street} la {n} nimisham thanni nindru pochu, valve paarunga."),
    ("electricity", "low", "The street light at the end of {street} flickers once in a while.",
     "{street} கடைசியில் உள்ள தெருவிளக்கு அவ்வப்போது மினுங்குகிறது.", "{street} के आखिर की स्ट्रीट लाइट कभी-कभी टिमटिमाती है।",
     "{street} kadaisila irukkura street light appappo minukkudhu."),
]

# urgent situations without any of our danger words: (department, en, ta, hi, tanglish)
URGENT = [
    ("electricity", "My father depends on a home oxygen machine and we have had no electricity since {when}.",
     "என் தந்தைக்கு வீட்டில் ஆக்சிஜன் இயந்திரம் தேவை, {when} முதல் மின்சாரம் இல்லை.",
     "मेरे पिता को घर पर ऑक्सीजन मशीन चाहिए और {when} से बिजली नहीं है।",
     "Appa ku veetla oxygen machine venum, {when} irundhu current illa."),
    ("electricity", "A patient who needs a ventilator lives in our house on {street} and the power went off hours ago.",
     "{street} எங்கள் வீட்டில் வென்டிலேட்டர் தேவைப்படும் நோயாளி இருக்கிறார், பல மணி நேரமாக மின்சாரம் இல்லை.",
     "{street} में हमारे घर में वेंटिलेटर वाला मरीज है और कई घंटों से बिजली नहीं है।",
     "{street} la enga veetla ventilator venum nu oru patient irukkaanga, pala manineramaa current illa."),
    ("roads", "Students walking to school keep slipping into the uncovered pit on {street}.",
     "{street} இல் மூடப்படாத குழியில் பள்ளி மாணவர்கள் தொடர்ந்து தவறி விழுகிறார்கள்.",
     "{street} पर खुले गड्ढे में स्कूल जाने वाले विद्यार्थी बार-बार गिर रहे हैं।",
     "{street} la moodaama irukkura kuzhi la school maanavargal thirumba thirumba vizhuraanga."),
    ("roads", "A bike rider fell into the broken road edge on {street} an hour ago and cannot get up.",
     "{street} சாலை ஓரத்தில் ஒரு மணி நேரம் முன் பைக்கில் வந்தவர் விழுந்து எழ முடியாமல் இருக்கிறார்.",
     "{street} पर एक घंटे पहले सड़क के किनारे बाइक सवार गिर गया और उठ नहीं पा रहा।",
     "{street} la oru mani neram munnaadi bike la vandhavar vizhundhutu ezhunthirikka mudiyala."),
    ("water", "Several people in our lane are vomiting after drinking the tap water on {street}.",
     "{street} தெருவில் குழாய் நீர் குடித்த பலர் வாந்தி எடுக்கிறார்கள்.",
     "{street} की गली में नल का पानी पीने के बाद कई लोग उल्टी कर रहे हैं।",
     "{street} la tap thanni kudichittu niraiya per vaandhi edukkuraanga."),
    ("police", "A group of men is beating a shopkeeper with sticks on {street} right now.",
     "{street} இல் ஒரு கடைக்காரரை சிலர் இப்போது கம்புகளால் அடிக்கிறார்கள்.",
     "{street} पर कुछ लोग अभी एक दुकानदार को लाठियों से पीट रहे हैं।",
     "{street} la oru kadaikaararai konjam per ippo kambaala adikkiraanga."),
    ("electricity", "The transformer on {street} is hissing loudly and thick smoke is rising from it.",
     "{street} இல் உள்ள மின்மாற்றி பெரும் சத்தத்துடன் அடர்ந்த புகை விடுகிறது.",
     "{street} का ट्रांसफॉर्मर तेज़ आवाज़ कर रहा है और उससे गाढ़ा धुआँ निकल रहा है।",
     "{street} la irukkura transformer periya sathathoda adarndha pugai vittukittu irukku."),
    ("health", "An elderly man on {street} collapsed at home and no one has come to help for an hour.",
     "{street} இல் ஒரு முதியவர் வீட்டில் மயங்கி விழுந்தார், ஒரு மணி நேரமாக உதவி வரவில்லை.",
     "{street} पर एक बुज़ुर्ग घर में बेहोश हो गए और एक घंटे से कोई मदद नहीं आई।",
     "{street} la oru periyavar veetla mayangi vizhundhutaar, oru mani neramaa yaarum udhavikku varala."),
    ("sanitation", "Sewage is flowing into the houses on {street} and an old couple cannot leave their room.",
     "{street} இல் வீடுகளுக்குள் கழிவுநீர் புகுந்துவிட்டது, ஒரு முதிய தம்பதி அறையை விட்டு வெளியே வர முடியவில்லை.",
     "{street} में घरों के अंदर सीवर का पानी घुस गया है और एक बुज़ुर्ग दंपति कमरे से बाहर नहीं निकल पा रहे।",
     "{street} la veedukkulla kazhivu neer pugundhuduchu, oru vayasaana dhampathi room vittu veliya varamudiyala."),
]
WHEN = [("yesterday morning", "நேற்று காலை", "कल सुबह", "nethu kaalai"),
        ("last night", "நேற்று இரவு", "कल रात", "nethu raathri"),
        ("this morning", "இன்று காலை", "आज सुबह", "indru kaalai")]


def _ward_streets():
    with open(DATA / "wards.csv", encoding="utf-8-sig", newline="") as f:
        return [(r["ward"], s) for r in csv.DictReader(f) for s in r["streets"].split("|")]


def build(seed=11):
    rng = random.Random(seed)
    streets = _ward_streets()
    rows = []

    def add(kind, text, lang, dept, urg, ward):
        rows.append(dict(text=text, language=lang, department=dept, urgency=urg, ward=ward, source="text",
                         issue_id=f"hard_{kind}", petitioner="", notes="hard-example|first-draft-translation" if lang != "en" else "hard-example"))

    # 1. landmark traps: each (issue, landmark) pair twice, in two different languages
    for dept, urg, *tpl in LANDMARK_ISSUES:
        for lm_key, names in LANDMARKS.items():
            for lang in rng.sample(LANGS, 2):
                i = LANGS.index(lang)
                ward, _ = rng.choice(streets)
                add("landmark", tpl[i].format(lm=names[i]), lang, dept, urg, ward)
    # 2. negated danger words and non-outbreak health camps
    for dept, urg, *tpl in NEG_BASE:
        for _ in range(4):
            lang = rng.choice(LANGS); i = LANGS.index(lang)
            ward, street = rng.choice(streets)
            tail = rng.choice(NEG_TAILS)[i]
            add("negated", f"{tpl[i].format(street=street)} {tail}", lang, dept, urg, ward)
    for tpl in CAMPS:
        for lang in LANGS:
            i = LANGS.index(lang)
            ward, street = rng.choice(streets)
            add("camp", tpl[i].format(street=street), lang, "health", "low", ward)
    for dept, urg, *tpl in SHORT:
        for lang in LANGS:
            for _ in range(2):
                i = LANGS.index(lang)
                ward, street = rng.choice(streets)
                add("shortdur", tpl[i].format(street=street, n=rng.choice([2, 3, 4, 5, 6, 10])), lang, dept, urg, ward)
    # 3. urgent without any danger keyword
    for dept, *tpl in URGENT:
        for lang in LANGS:
            i = LANGS.index(lang)
            ward, street = rng.choice(streets)
            when = rng.choice(WHEN)[i]
            add("nokeyword", tpl[i].format(street=street, when=when), lang, dept, "high", ward)
    return rows


def main():
    path = DATA / "train.csv"
    with open(path, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        cols = rd.fieldnames
        old = [r for r in rd if not r["issue_id"].startswith("hard_")]
    nxt = max(int(r["id"][1:]) for r in old) + 1
    new = build()
    for k, r in enumerate(new):
        r["id"] = f"T{nxt + k:04d}"
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(old + new)
    from collections import Counter
    print(f"train.csv: {len(old)} base rows + {len(new)} hard rows = {len(old) + len(new)}")
    print(Counter(r["issue_id"] for r in new))


if __name__ == "__main__":
    main()
