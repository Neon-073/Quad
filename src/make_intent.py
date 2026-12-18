"""Generated training examples for the intent gate (is this a clear petition, a vague one, a fragment, or not a petition?).

Replaces a short hand-typed list so the gate learns patterns rather than memorising a few sentences. Synthetic, seeded.
Tamil, Hindi and Tanglish lines are first drafts for native-speaker review.
"""
import random

LANDMARKS = [("the school", "பள்ளி", "स्कूल", "school"), ("the temple", "கோயில்", "मंदिर", "temple"),
             ("the market", "சந்தை", "बाज़ार", "market"), ("the park", "பூங்கா", "पार्क", "park"),
             ("the bridge", "பாலம்", "पुल", "paalam"), ("the main junction", "முக்கிய சந்திப்பு", "मुख्य चौराहा", "main junction"),
             ("the bus stop", "பேருந்து நிறுத்தம்", "बस स्टॉप", "bus stop"), ("our colony gate", "எங்கள் காலனி வாசல்", "हमारी कॉलोनी का गेट", "colony gate")]
VAGUE = [  # ambiguous: a place or object but no clear problem
    ("There is something wrong near {lm}.", "{lm} அருகே ஏதோ பிரச்சனை இருக்கிறது.", "{lm} के पास कुछ गड़बड़ है।", "{lm} pakkathula edho problem irukku."),
    ("Please look at the area around {lm}.", "{lm} சுற்றி உள்ள இடத்தைப் பாருங்கள்.", "{lm} के आसपास का इलाका देख लीजिए।", "{lm} suthi irukkura idatha paarunga."),
    ("Issue at {lm}, kindly check.", "{lm} இடத்தில் ஒரு விஷயம் உள்ளது, பார்க்கவும்.", "{lm} पर एक मसला है, कृपया देखें।", "{lm} la oru vishayam irukku, paarunga."),
    ("We have a situation by {lm}.", "{lm} பக்கத்தில் ஒரு சூழ்நிலை உள்ளது.", "{lm} के पास एक स्थिति बनी है।", "{lm} pakkam oru nilamai irukku."),
]
FRAGMENTS = ["please", "sir", "madam", "request", "ok", "hi", "need help", "complaint", "emergency", "kindly help", "வணக்கம்", "உதவி",
             "नमस्ते", "मदद", "sir please", "vanakkam", "help me", "light", "garbage", "pothole", "police", "doctor", "road", "மின்சாரம்", "सड़क",
             "bijli", "kuppai"]
OFFTOPIC = [  # not a government service request at all
    ("Can you tell me today's gold price?", "இன்றைய தங்க விலை என்ன?", "आज सोने का भाव क्या है?", "Indha naal gold rate enna?"),
    ("I am selling my old bike, anyone interested?", "என் பழைய பைக்கை விற்க வேண்டும், யாராவது வாங்குவீர்களா?", "मैं अपनी पुरानी बाइक बेच रहा हूँ, कोई लेगा?", "En pazhaiya bike vikkanum, yaaravadhu vaanguveengala?"),
    ("Please share a good recipe for sambar.", "சாம்பார் செய்முறை ஒன்று சொல்லுங்கள்.", "सांभर की अच्छी रेसिपी बताइए।", "Sambar recipe konjam sollunga."),
    ("When is the next full moon, my astrologer is asking.", "அடுத்த பௌர்ணமி எப்போது, ஜோசியர் கேட்கிறார்.", "अगली पूर्णिमा कब है, पंडित जी पूछ रहे हैं।", "Adutha pournami eppo, josiyar kekkuraar."),
    ("My daughter needs admission in a private engineering college.", "என் மகளுக்கு தனியார் பொறியியல் கல்லூரியில் சேர்க்கை வேண்டும்.", "मेरी बेटी को निजी इंजीनियरिंग कॉलेज में दाखिला चाहिए।", "En ponnukku private engineering college la seat venum."),
    ("I want to open a savings account, which bank is best?", "சேமிப்புக் கணக்கு தொடங்க எந்த வங்கி நல்லது?", "बचत खाता खोलना है, कौन सा बैंक अच्छा है?", "Savings account open panna entha bank nalladhu?"),
    ("Suggest a nice place for a family holiday.", "குடும்பத்துடன் சுற்றுலா செல்ல நல்ல இடம் சொல்லுங்கள்.", "परिवार के साथ छुट्टी मनाने की अच्छी जगह बताइए।", "Family tour ku nalla idam sollunga."),
    ("Thank you all for the wonderful wedding invitation.", "அழகான திருமண அழைப்பிற்கு அனைவருக்கும் நன்றி.", "शादी के सुंदर निमंत्रण के लिए सभी का धन्यवाद।", "Kalyana azhaippukku ellarukkum nandri."),
    ("Which online course is best for learning Python?", "பைதான் கற்க எந்த ஆன்லைன் படிப்பு சிறந்தது?", "पाइथन सीखने के लिए कौन सा ऑनलाइन कोर्स अच्छा है?", "Python kathukka entha online course nalladhu?"),
    ("My laptop is slow, how do I speed it up?", "என் லேப்டாப் மெதுவாக உள்ளது, வேகமாக்குவது எப்படி?", "मेरा लैपटॉप धीमा है, उसे तेज़ कैसे करूँ?", "En laptop slow, epdi fast panradhu?"),
    ("Does anyone know a good tailor?", "நல்ல தையல்காரர் யாராவது தெரியுமா?", "कोई अच्छा दर्ज़ी जानता है क्या?", "Nalla tailor yaarukkavadhu theriyuma?"),
    ("What time does the new film start?", "புதிய படம் எத்தனை மணிக்கு தொடங்குகிறது?", "नई फिल्म कितने बजे शुरू होती है?", "Pudhu padam ethanai manikku aarambam?"),
]
LANGS = ["en", "ta", "hi", "tanglish"]


def build(seed=5):
    """Returns rows (text, intent, department, language) in the same shape train_context.py already uses."""
    rng = random.Random(seed)
    rows = []
    for tpl in VAGUE:
        for lm in LANDMARKS:
            lang = rng.choice(LANGS); i = LANGS.index(lang)
            rows.append((tpl[i].format(lm=lm[i]), "ambiguous", "none", lang))
    for f in FRAGMENTS:
        rows.append((f, "incomplete", "none", "en" if f.isascii() else ("ta" if "\u0b80" <= f[0] <= "\u0bff" else "hi")))
    for tpl in OFFTOPIC:
        for i, lang in enumerate(LANGS):
            rows.append((tpl[i], "unrelated", "none", lang))
    return rows
