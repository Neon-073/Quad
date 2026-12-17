"""Seeded generator for synthetic petitions (no real data).

Usage:
    python src/make_data.py                 # writes data/train.csv and data/duplicate_pairs.csv
    python src/make_data.py --n 400 --seed 7

Outputs
    data/train.csv            id,text,language,department,urgency,ward,source,issue_id,petitioner,notes
    data/duplicate_pairs.csv  id_a,id_b,is_duplicate,note

IMPORTANT: Tamil, Hindi and Tanglish phrasings below are first drafts. Have a native speaker
on the team review and correct them before you trust any per-language numbers.
The hand-made test set (data/test_handmade.csv) must be written by the team separately.
"""
import argparse
import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Each issue: base urgency, whether duration (4+ days) or vulnerable people escalate it to high,
# and phrasings per language. Slots: {street}, {days}.
ISSUES = [
    # ---------------- water ----------------
    dict(id="water_no_supply", dept="water", base="mid", escalate=True,
         en=["No water supply on {street} for {days} days.",
             "Water has not come to our area near {street} for the last {days} days."],
         ta="{street} பகுதியில் {days} நாட்களாக தண்ணீர் வரவில்லை.",
         hi="{street} में {days} दिनों से पानी नहीं आ रहा है।",
         tg="{street} la {days} naala thanni varala, konjam paarunga."),
    dict(id="water_dirty", dept="water", base="mid", escalate=False,
         en=["Drinking water is dirty and smells bad on {street}.",
             "The tap water near {street} is muddy and not fit to drink."],
         ta="{street} பகுதியில் குடிநீர் அழுக்காகவும் துர்நாற்றத்துடனும் வருகிறது.",
         hi="{street} में पीने का पानी गंदा है और बदबू आ रही है।",
         tg="{street} la kudineer romba ashingama smell adikkuthu."),
    dict(id="water_pipe_burst", dept="water", base="high", escalate=False,
         en=["Water pipe burst near {street}, water is flooding the road.",
             "A main water pipeline is broken on {street} and the street is flooded."],
         ta="{street} அருகே குடிநீர் குழாய் உடைந்து தெருவில் தண்ணீர் வெள்ளமாக ஓடுகிறது.",
         hi="{street} के पास पानी की पाइपलाइन फट गई है, सड़क पर पानी भर रहा है।",
         tg="{street} pakkathula water pipe odanjiduchu, road la thanni ottuthu."),
    dict(id="water_low_pressure", dept="water", base="low", escalate=False,
         en=["Water pressure is very low in the mornings on {street}.",
             "Low water pressure on {street}, the tank takes hours to fill."],
         ta="{street} பகுதியில் காலையில் தண்ணீர் அழுத்தம் மிகவும் குறைவாக உள்ளது.",
         hi="{street} में सुबह पानी का दबाव बहुत कम रहता है।",
         tg="{street} la morning la water pressure romba kammiya irukku."),
    # ---------------- roads ----------------
    dict(id="roads_pothole", dept="roads", base="mid", escalate=False,
         en=["Big pothole on {street} is damaging vehicles.",
             "There is a deep pothole in the middle of {street}."],
         ta="{street} சாலையில் பெரிய பள்ளம் உள்ளது, வாகனங்கள் சேதமடைகின்றன.",
         hi="{street} की सड़क पर बड़ा गड्ढा है, गाड़ियों को नुकसान हो रहा है।",
         tg="{street} road la periya pallam irukku, vandi damage aaguthu."),
    dict(id="roads_open_manhole", dept="roads", base="high", escalate=False,
         en=["Open manhole on {street}, very dangerous for children and vehicles.",
             "The manhole cover is missing on {street}, someone may fall in."],
         ta="{street} இல் திறந்த சாக்கடை மூடி உள்ளது, குழந்தைகளுக்கும் வாகனங்களுக்கும் மிகவும் ஆபத்து.",
         hi="{street} पर मैनहोल खुला है, बच्चों और गाड़ियों के लिए बहुत खतरनाक है।",
         tg="{street} la manhole open ah irukku, kuzhandhaigalukku romba aabathu."),
    dict(id="roads_broken", dept="roads", base="mid", escalate=False,
         en=["The road on {street} is broken after the rain, please repair it.",
             "{street} road has been damaged by the recent rain and needs repair."],
         ta="மழைக்குப் பிறகு {street} சாலை உடைந்துவிட்டது, சரி செய்யவும்.",
         hi="बारिश के बाद {street} की सड़क टूट गई है, कृपया मरम्मत करें।",
         tg="mazhaikku apram {street} road udanjiduchu, please repair pannunga."),
    dict(id="roads_zebra", dept="roads", base="low", escalate=False,
         en=["Request to paint a zebra crossing near {street}.",
             "Please add a pedestrian crossing on {street}."],
         ta="{street} அருகே பாதசாரி கடவு கோடு வரைய வேண்டுகிறேன்.",
         hi="{street} के पास ज़ेबरा क्रॉसिंग बनाने का अनुरोध है।",
         tg="{street} pakkathula zebra crossing podunga please."),
    # ---------------- electricity ----------------
    dict(id="elec_live_wire", dept="electricity", base="high", escalate=False,
         en=["Live wire hanging near the school gate on {street}.",
             "An electric wire has fallen on {street}, it is sparking."],
         ta="{street} பள்ளி வாசல் அருகே மின்கம்பி அறுந்து தொங்குகிறது, உடனே சரிசெய்யவும்.",
         hi="{street} पर स्कूल के गेट के पास बिजली का तार लटक रहा है, तुरंत ठीक करें।",
         tg="{street} la school gate pakkathula current wire arundhu thongudhu, udane paarunga."),
    dict(id="elec_street_light", dept="electricity", base="mid", escalate=False,
         en=["Street light is not working on {street} for {days} days.",
             "The street lamp near {street} has been off for {days} days."],
         ta="{street} இல் {days} நாட்களாக தெருவிளக்கு எரியவில்லை.",
         hi="{street} में {days} दिनों से स्ट्रीट लाइट नहीं जल रही है।",
         tg="{street} la {days} naala street light eriyala."),
    dict(id="elec_power_cut", dept="electricity", base="mid", escalate=True,
         en=["Power cut every night on {street} for {days} days.",
             "We have had no electricity at night near {street} for {days} days."],
         ta="{street} பகுதியில் {days} நாட்களாக இரவில் மின்வெட்டு ஏற்படுகிறது.",
         hi="{street} में {days} दिनों से रात में बिजली कटौती हो रही है।",
         tg="{street} la {days} naala night la current cut aaguthu."),
    dict(id="elec_pole_shift", dept="electricity", base="low", escalate=False,
         en=["Request to shift the electric pole on {street}.",
             "The electricity pole on {street} blocks the entrance, please move it."],
         ta="{street} இல் உள்ள மின்கம்பத்தை இடமாற்றம் செய்ய வேண்டுகிறேன்.",
         hi="{street} पर बिजली के खंभे को हटाने का अनुरोध है।",
         tg="{street} la irukkura current pole-a mathunga please."),
    # ---------------- sanitation ----------------
    dict(id="san_garbage", dept="sanitation", base="mid", escalate=True,
         en=["Garbage has not been collected on {street} for {days} days.",
             "Waste is piling up near {street}, no collection for {days} days."],
         ta="{street} இல் {days} நாட்களாக குப்பை எடுக்கப்படவில்லை.",
         hi="{street} में {days} दिनों से कचरा नहीं उठाया गया है।",
         tg="{street} la {days} naala kuppai edukkala."),
    dict(id="san_sewage", dept="sanitation", base="mid", escalate=False,
         en=["Drain is overflowing with sewage near {street}.",
             "Sewage water is flowing on the road at {street}."],
         ta="{street} அருகே சாக்கடை நிரம்பி கழிவுநீர் தெருவில் ஓடுகிறது.",
         hi="{street} के पास नाला उफन रहा है और गंदा पानी सड़क पर बह रहा है।",
         tg="{street} pakkathula drainage overflow aagi kazhivu neer road la oduthu."),
    dict(id="san_dead_animal", dept="sanitation", base="mid", escalate=False,
         en=["Dead animal lying on {street}, there is a bad smell.",
             "A dead dog has been on {street} since morning and nobody removed it."],
         ta="{street} இல் இறந்த விலங்கு கிடக்கிறது, துர்நாற்றம் வீசுகிறது.",
         hi="{street} पर मरा हुआ जानवर पड़ा है, बहुत बदबू आ रही है।",
         tg="{street} la seththa vilangu kedakku, romba smell."),
    dict(id="san_dustbin", dept="sanitation", base="low", escalate=False,
         en=["Request for more dustbins near the market on {street}.",
             "Please place dustbins on {street}, people throw waste on the road."],
         ta="{street} சந்தை அருகே கூடுதல் குப்பைத் தொட்டிகள் வைக்க வேண்டுகிறேன்.",
         hi="{street} पर बाज़ार के पास और डस्टबिन लगाने का अनुरोध है।",
         tg="{street} market pakkathula innum dustbin vaingga please."),
    # ---------------- health ----------------
    dict(id="health_mosquito", dept="health", base="high", escalate=False,
         en=["Mosquitoes and stagnant water near {street}, fever cases are rising.",
             "Many people near {street} have fever, there is stagnant water breeding mosquitoes."],
         ta="{street} அருகே கொசுக்களும் தேங்கிய நீரும் உள்ளன, காய்ச்சல் பாதிப்பு அதிகரிக்கிறது.",
         hi="{street} के पास मच्छर और जमा हुआ पानी है, बुखार के मामले बढ़ रहे हैं।",
         tg="{street} pakkathula kosu, thengina thanni, fever cases athigamaaguthu."),
    dict(id="health_no_doctor", dept="health", base="mid", escalate=True,
         en=["The government clinic near {street} has had no doctor for {days} days.",
             "No doctor available at the health centre on {street} for {days} days."],
         ta="{street} அரசு மருத்துவமனையில் {days} நாட்களாக மருத்துவர் இல்லை.",
         hi="{street} के सरकारी क्लिनिक में {days} दिनों से डॉक्टर नहीं है।",
         tg="{street} government clinic la {days} naala doctor illa."),
    dict(id="health_camp", dept="health", base="low", escalate=False,
         en=["Request for a health camp near {street}.",
             "Please organise a free medical camp on {street}."],
         ta="{street} பகுதியில் மருத்துவ முகாம் நடத்த வேண்டுகிறேன்.",
         hi="{street} में स्वास्थ्य शिविर लगाने का अनुरोध है।",
         tg="{street} la health camp nadathunga please."),
    dict(id="health_ambulance", dept="health", base="high", escalate=False,
         en=["Patient is in critical condition on {street}, ambulance is not coming.",
             "We called for an ambulance to {street} an hour ago, a sick person is waiting."],
         ta="{street} இல் நோயாளி ஆபத்தான நிலையில் உள்ளார், ஆம்புலன்ஸ் வரவில்லை.",
         hi="{street} पर मरीज की हालत गंभीर है, एम्बुलेंस नहीं आ रही है।",
         tg="{street} la patient serious ah irukkaru, ambulance varala."),
    # ---------------- police ----------------
    dict(id="police_theft", dept="police", base="mid", escalate=False,
         en=["Theft happened near {street} last night, the lock was broken.",
             "Someone broke into a shop on {street} last night and stole goods."],
         ta="நேற்று இரவு {street} இல் திருட்டு நடந்தது, பூட்டை உடைத்துள்ளனர்.",
         hi="कल रात {street} में चोरी हुई, ताला तोड़ा गया है।",
         tg="nethu night {street} la thirudu nadanthuchu, lock-a odachirukkanga."),
    dict(id="police_weapons", dept="police", base="high", escalate=False,
         en=["A group is fighting with weapons near {street}, send police immediately.",
             "Some people are attacking each other with sticks on {street}."],
         ta="{street} அருகே சிலர் ஆயுதங்களுடன் சண்டையிடுகிறார்கள், உடனே போலீஸ் வேண்டும்.",
         hi="{street} के पास कुछ लोग हथियारों के साथ झगड़ रहे हैं, तुरंत पुलिस भेजें।",
         tg="{street} pakkathula konjam perr aayudhathoda sandai poduranga, udane police venum."),
    dict(id="police_noise", dept="police", base="low", escalate=False,
         en=["Loud music late at night near {street}, we cannot sleep.",
             "Very loud speakers every night on {street}, please stop the noise."],
         ta="{street} அருகே இரவு தாமதமாக அதிக சத்தத்தில் பாடல்கள் போடுகிறார்கள், தூங்க முடியவில்லை.",
         hi="{street} के पास देर रात तेज़ संगीत बज रहा है, सो नहीं पा रहे हैं।",
         tg="{street} pakkathula late night loud music, thoonga mudiyala."),
    dict(id="police_patrol", dept="police", base="low", escalate=False,
         en=["Request for more police patrol near the school on {street}.",
             "Please increase police patrolling on {street}."],
         ta="{street} பள்ளி அருகே போலீஸ் ரோந்தை அதிகரிக்க வேண்டுகிறேன்.",
         hi="{street} पर स्कूल के पास पुलिस गश्त बढ़ाने का अनुरोध है।",
         tg="{street} school pakkathula police patrol athigam pannunga."),
]

# Extra Tamil and Tanglish phrasings per issue (added so the models see more than ONE Tamil and ONE Tanglish wording
# of every problem). Drafts: a native speaker should review them. Issues whose urgency depends on duration keep {days}.
EXTRA = {
    "water_no_supply": dict(
        ta=["{street} வீடுகளுக்கு {days} நாளாக குழாயில் நீர் வரவே இல்லை.",
            "{street} அருகில் கடந்த {days} நாட்களாக குடிக்க தண்ணீர் கிடைக்கவில்லை, உதவுங்கள்."],
        tg=["{street} side la {days} naalaa kudikka thanni kidaikkala.",
            "Engal {street} la tap la thanni vara maatenguthu, {days} naal aachu."]),
    "water_dirty": dict(
        ta=["{street} குழாய் நீர் கலங்கலாக உள்ளது, குடிக்க முடியவில்லை.",
            "{street} பகுதியில் வரும் தண்ணீரில் கெட்ட வாசனை வருகிறது."],
        tg=["{street} la tap thanni kalangala varudhu, kudikka mudiyala.",
            "{street} la vara thanni la kettavaasanai adikkuthu."]),
    "water_pipe_burst": dict(
        ta=["{street} இல் தண்ணீர் குழாய் வெடித்து சாலை முழுவதும் நீர் தேங்கி நிற்கிறது.",
            "{street} அருகே பெரிய குடிநீர் குழாய் சேதமடைந்து தண்ணீர் வீணாகிறது."],
        tg=["{street} la pipeline udanju thanni veenaa pogudhu, road la veLLam.",
            "{street} la periya pipe leak aagi street muzhuka thanni."]),
    "water_low_pressure": dict(
        ta=["{street} பகுதியில் குழாயில் தண்ணீர் மெதுவாகவே வருகிறது.",
            "{street} வீடுகளில் மாடிக்கு தண்ணீர் ஏறவில்லை, அழுத்தம் குறைவு."],
        tg=["{street} la tap la thanni mella dhaan varudhu, pressure kammi.",
            "{street} la mela tank ku thanni yeralai, pressure illa."]),
    "roads_pothole": dict(
        ta=["{street} நடுவே ஆழமான குழி உருவாகியுள்ளது.",
            "{street} சாலையில் உள்ள பள்ளத்தால் விபத்துகள் நடக்கின்றன."],
        tg=["{street} nadula aazhamaana kuzhi irukku, accident aagum polarukku.",
            "{street} road la oru periya pallam, bike ellaam vizhuthu."]),
    "roads_open_manhole": dict(
        ta=["{street} அருகே சாக்கடை மூடி இல்லாமல் திறந்து கிடக்கிறது, யாராவது விழுந்துவிடுவார்கள்.",
            "{street} இல் மேன்ஹோல் மூடப்படாமல் உள்ளது, இரவில் மிகவும் ஆபத்து."],
        tg=["{street} la manhole mela moodi illa, yaaravadhu vizhundhuduvaanga.",
            "{street} la drainage manhole thorandhu kedakku, raathiri romba risk."]),
    "roads_broken": dict(
        ta=["{street} சாலை மழையால் சேதமடைந்து நடக்கவே முடியவில்லை, சீரமைக்கவும்.",
            "{street} இல் தார் சாலை பெயர்ந்து கிடக்கிறது."],
        tg=["{street} road mazhai la romba damage aagiduchu, sari pannunga.",
            "{street} la thaar road pichikittu kedakku."]),
    "roads_zebra": dict(
        ta=["{street} அருகே பள்ளி குழந்தைகள் சாலை கடக்க கடவுப்பாதை அமைக்கவும்.",
            "{street} இல் பாதசாரிகளுக்கு கோடு போட்டு தருமாறு கேட்டுக்கொள்கிறேன்."],
        tg=["{street} la nadakkara aalungalukku crossing line illa, podunga.",
            "{street} pakkam pedestrian crossing vendum nu request."]),
    "elec_live_wire": dict(
        ta=["{street} இல் மின் கம்பி தரையில் விழுந்து தீப்பொறி வருகிறது.",
            "{street} வீடுகள் அருகே அறுந்த மின்சார வயர் தொங்குகிறது, ஆபத்து."],
        tg=["{street} la current wire arundhu keezha vizhundhu spark aaguthu.",
            "{street} la veedu pakkathula wire thongudhu, shock adikkum."]),
    "elec_street_light": dict(
        ta=["{street} இல் தெரு விளக்குகள் ஒளிர்வதில்லை, இருட்டாக உள்ளது.",
            "{street} சந்திப்பில் விளக்கு பழுதாகி பல நாட்கள் ஆகிறது."],
        tg=["{street} la light ellaam off, raathiri full irutu.",
            "{street} la vilakku kedu aagi niraya naal aachu."]),
    "elec_power_cut": dict(
        ta=["{street} வீடுகளில் {days} நாட்களாக கரண்ட் இல்லை.",
            "{street} இல் {days} நாளாக மின்சாரம் துண்டிக்கப்பட்டுள்ளது, மக்கள் சிரமப்படுகிறார்கள்."],
        tg=["{street} la {days} naalaa current illa, veetula irukka mudiyala.",
            "{street} la {days} naal aache power cut, yaarum varala."]),
    "elec_pole_shift": dict(
        ta=["{street} இல் சாலை நடுவே உள்ள மின் கம்பத்தை ஓரமாக மாற்றி வைக்கவும்.",
            "{street} அருகே மின் கம்பம் வாகனங்களுக்கு இடையூறாக உள்ளது, இடம் மாற்றுங்கள்."],
        tg=["{street} la road nadula irukkura current kambatha orama maathunga.",
            "{street} la pole vandi povadharku thadai, edam maathi vaiyunga."]),
    "san_garbage": dict(
        ta=["{street} இல் {days} நாட்களாக குப்பை அகற்றப்படவில்லை, தெரு முழுவதும் நாற்றம்.",
            "{street} பகுதியில் குப்பை வண்டி {days} நாளாக வரவில்லை."],
        tg=["{street} la {days} naalaa kuppai eduka aalu varala, vaasanai thaangala.",
            "{street} la kuppai vandi {days} naal aache vara maatengudhu."]),
    "san_sewage": dict(
        ta=["{street} இல் கழிவுநீர் கால்வாய் நிரம்பி தெருவில் பெருக்கெடுக்கிறது.",
            "{street} பகுதியில் சாக்கடை அடைப்பால் கழிவுநீர் வீடுகளுக்குள் வருகிறது."],
        tg=["{street} la kaal vaai nirambi kazhivu neer street la oduthu.",
            "{street} la saakkadai adaichikichu, kazhivu neer veetukkulla varudhu."]),
    "san_dead_animal": dict(
        ta=["{street} சாலையோரத்தில் இறந்த விலங்கு கிடக்கிறது, அகற்றவும்.",
            "{street} இல் செத்த மாடு கிடப்பதால் துர்நாற்றம் வீசுகிறது."],
        tg=["{street} la road orathula sethu pona maadu kedakku, edukkunga.",
            "{street} la sethavai kedakku, naatram romba."]),
    "san_dustbin": dict(
        ta=["{street} இல் குப்பைத் தொட்டி இல்லை, இரண்டு தொட்டிகள் வைக்கக் கோருகிறேன்.",
            "{street} அருகே புதிய குப்பைத் தொட்டிகளை நிறுவ வேண்டும்."],
        tg=["{street} la kuppai thotti illa, konjam vaikka mudiyuma.",
            "{street} pakkam pudhu dustbin vaikanum nu keakkuren."]),
    "health_mosquito": dict(
        ta=["{street} பகுதியில் கொசு அதிகமாகி பலருக்கு டெங்கு காய்ச்சல் வந்துள்ளது.",
            "{street} இல் தேங்கிய நீரால் கொசு பெருகி மக்கள் நோய்வாய்ப்படுகிறார்கள்."],
        tg=["{street} la kosu romba adhigam, neraya perukku dengue fever.",
            "{street} la thanni thengi kosu perugi makkal udambu sari illama irukkaanga."]),
    "health_no_doctor": dict(
        ta=["{street} அருகிலுள்ள மருந்தகத்தில் {days} நாட்களாக மருத்துவர் வரவில்லை.",
            "{street} சுகாதார நிலையத்தில் {days} நாளாக டாக்டர் இல்லை, நோயாளிகள் அவதி."],
        tg=["{street} pakkathula dispensary la {days} naalaa doctor varala.",
            "{street} health centre la {days} naal aachu doctor illa, patients kashtam."]),
    "health_camp": dict(
        ta=["{street} பகுதியில் இலவச மருத்துவ முகாம் நடத்த வேண்டுகிறேன்.",
            "{street} மக்களுக்காக உடல்நல பரிசோதனை முகாம் ஏற்பாடு செய்யவும்."],
        tg=["{street} la free medical camp nadathunga please.",
            "{street} makkalukku health checkup camp vechaa nalla irukkum."]),
    "health_ambulance": dict(
        ta=["{street} இல் நோயாளியை அழைத்துச் செல்ல ஆம்புலன்ஸ் வரவில்லை, உடனடி உதவி தேவை.",
            "{street} அருகே அவசர ஊர்தி மிகவும் தாமதமாக வந்தது, உயிருக்கு ஆபத்து."],
        tg=["{street} la patient ku ambulance varala, udane help venum.",
            "{street} la ambulance romba late aa vandhuchu, uyirukku abathu."]),
    "police_theft": dict(
        ta=["{street} இல் நேற்று இரவு வீடு புகுந்து நகை திருடப்பட்டது.",
            "{street} அருகே ஒரு கடையில் பூட்டை உடைத்து பணம் திருடிச் சென்றுள்ளனர்."],
        tg=["{street} la nethu night veetukkulla pugundhu nagai thirudittu poitaanga.",
            "{street} la kadai poottu odachu panam thirudiruka."]),
    "police_weapons": dict(
        ta=["{street} இல் சிலர் கத்தியுடன் சுற்றித் திரிந்து மக்களை பயமுறுத்துகிறார்கள்.",
            "{street} அருகே கும்பல் ஆயுதங்களுடன் மோதிக்கொள்கிறது, போலீஸ் உடனே வேண்டும்."],
        tg=["{street} la sila per kathi vechitu sutthi makkala bayamuruthuranga.",
            "{street} la gang aayudhathoda motha poranga, police udane vaanga."]),
    "police_noise": dict(
        ta=["{street} இல் இரவு தாமதமாக ஒலிபெருக்கி வைத்து தொந்தரவு செய்கிறார்கள்.",
            "{street} பகுதியில் இரவில் அதிக சத்தம் வருவதால் தூங்க முடியவில்லை."],
        tg=["{street} la night laate speaker pottu disturb pannuranga.",
            "{street} la raathri romba satham, thookam varala."]),
    "police_patrol": dict(
        ta=["{street} இல் இரவு நேர காவல் ரோந்தை அதிகப்படுத்த கோருகிறேன்.",
            "{street} பகுதியில் பாதுகாப்புக்காக போலீஸ் வாகனம் வந்து செல்லட்டும்."],
        tg=["{street} la night time police rounds konjam adhigam pannunga.",
            "{street} la paadhukaapukku police jeep vandhu poganum."]),
}
for _i in ISSUES:
    _x = EXTRA.get(_i["id"], {})
    _i["ta"] = [_i["ta"]] + _x.get("ta", [])
    _i["tg"] = [_i["tg"]] + _x.get("tg", [])

VULNERABLE = {
    "en": " Children and elderly people are suffering.",
    "ta": " குழந்தைகளும் முதியவர்களும் சிரமப்படுகிறார்கள்.",
    "hi": " बच्चे और बुजुर्ग परेशान हैं।",
    "tanglish": " Kuzhandhaigalum periyavangalum romba kashtapaduranga.",
}
OPENERS = ["", "", "", "Hello, ", "Respected Sir/Madam, ", "Request: ", "Complaint: "]
CLOSERS = ["", "", " Please take action.", " Kindly look into this.", " Please resolve this soon."]
NAMES = ["Ravi", "Meena", "Suresh", "Lakshmi", "Karthik", "Priya", "Arun", "Divya", "Mohan", "Anitha"]
LANG_WEIGHTS = [("en", 0.40), ("ta", 0.25), ("tanglish", 0.20), ("hi", 0.15)]


def load_wards():
    wards = {}
    with open(DATA / "wards.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            wards[row["ward"]] = row["streets"].split("|")
    return wards


def typo(text, rng):
    words = text.split(" ")
    cands = [i for i, w in enumerate(words) if len(w) > 4 and w.isascii() and w.isalpha()]
    if not cands:
        return text
    i = rng.choice(cands)
    w = words[i]
    j = rng.randrange(1, len(w) - 2)
    words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


def render(issue, lang, street, ward, days, vulnerable, rng, variant=None):
    """Return (text, notes list). `variant` picks the English phrasing (0 or 1)."""
    notes = []
    if lang == "en":
        v = rng.randrange(len(issue["en"])) if variant is None else variant % len(issue["en"])
        body = issue["en"][v].format(street=street, days=days).replace(" 1 days", " 1 day")
    else:
        key = {"ta": "ta", "hi": "hi", "tanglish": "tg"}[lang]
        body = rng.choice(issue[key]).format(street=street, days=days) if key != "hi" else issue[key].format(street=street, days=days)
    if vulnerable:
        body += VULNERABLE[lang]
    if lang == "en":
        opener = rng.choice(OPENERS)
        closer = rng.choice(CLOSERS)
        if issue["base"] == "high" or vulnerable:
            closer = rng.choice(["", " Please act urgently.", " This is an emergency."])
        text = opener + body + closer
        if rng.random() < 0.10:
            text = text.lower(); notes.append("lowercase")
        elif rng.random() < 0.04:
            text = text.upper(); notes.append("caps")
    elif lang == "tanglish":
        text = body + rng.choice(["", "", " please paarunga."])
        if rng.random() < 0.15:
            text = text.lower(); notes.append("lowercase")
    else:
        text = body
    if lang in ("en", "tanglish") and rng.random() < 0.20:
        text = typo(text, rng); notes.append("typo")
    # sometimes mention the ward, sometimes sign with a (synthetic) name
    if rng.random() < 0.40:
        text += f" {ward}."
        notes.append("ward-mentioned")
    petitioner = ""
    if rng.random() < 0.30:
        petitioner = rng.choice(NAMES)
        text += f" - {petitioner}"
    return text, petitioner, notes


def urgency_of(issue, days, vulnerable):
    if issue["escalate"] and (days >= 4 or vulnerable):
        return "high"
    return issue["base"]


def pick_lang(rng):
    r, acc = rng.random(), 0.0
    for lang, w in LANG_WEIGHTS:
        acc += w
        if r <= acc:
            return lang
    return "en"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=450, help="number of base petitions")
    ap.add_argument("--dups", type=int, default=36, help="number of planted duplicate petitions")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(DATA))
    args = ap.parse_args()
    rng = random.Random(args.seed)
    wards = load_wards()
    ward_names = sorted(wards)

    rows = []  # dicts, ids assigned at the end
    meta = []  # parallel list with generation details for planting duplicates

    def make(issue, lang, ward, street, days, vulnerable, variant=None):
        text, petitioner, notes = render(issue, lang, street, ward, days, vulnerable, rng, variant)
        return dict(text=text, language=lang, department=issue["dept"],
                    urgency=urgency_of(issue, days, vulnerable), ward=ward, source="text",
                    issue_id=issue["id"], petitioner=petitioner, notes="|".join(notes))

    for _ in range(args.n):
        issue = rng.choice(ISSUES)
        lang = pick_lang(rng)
        ward = rng.choice(ward_names)
        street = rng.choice(wards[ward])
        days = rng.randint(1, 7)
        vulnerable = issue["escalate"] and rng.random() < 0.30
        row = make(issue, lang, ward, street, days, vulnerable)
        rows.append(row)
        meta.append((issue, lang, ward, street, days, vulnerable))

    # plant duplicates: same issue, same street, same urgency, reworded (and often in another language)
    dup_of = []  # (index of original, index of duplicate)
    originals = rng.sample(range(args.n), args.dups)
    for k, oi in enumerate(originals):
        issue, lang, ward, street, days, vulnerable = meta[oi]
        if k % 3 != 2:  # two thirds cross-language
            new_lang = rng.choice([l for l, _ in LANG_WEIGHTS if l != lang])
        else:
            new_lang = lang
        for _try in range(10):
            variant = 1 if lang == "en" and new_lang == "en" else None
            dup = make(issue, new_lang, ward, street, days, vulnerable, variant)
            if dup["text"] != rows[oi]["text"]:
                break
        dup["notes"] = (dup["notes"] + "|" if dup["notes"] else "") + "planted-duplicate"
        rows.append(dup)
        meta.append((issue, new_lang, ward, street, days, vulnerable))
        dup_of.append((oi, len(rows) - 1))

    # shuffle with a fixed seed and assign ids
    order = list(range(len(rows)))
    rng.shuffle(order)
    new_index = {old: new for new, old in enumerate(order)}
    shuffled = [rows[i] for i in order]
    for n, r in enumerate(shuffled, 1):
        r["id"] = f"T{n:04d}"
    ids = {old: shuffled[new_index[old]]["id"] for old in range(len(rows))}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["id", "text", "language", "department", "urgency", "ward", "source", "issue_id", "petitioner", "notes"]
    with open(out / "train.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(shuffled)

    # duplicate pairs: positives (planted), negatives (same dept+ward different issue; same issue different ward)
    pairs = []
    for oi, di in dup_of:
        cross = "cross-language" if rows[oi]["language"] != rows[di]["language"] else "reworded"
        pairs.append((ids[oi], ids[di], 1, f"planted {cross}"))
    by_dept_ward, by_issue = {}, {}
    for i, r in enumerate(rows):
        by_dept_ward.setdefault((r["department"], r["ward"]), []).append(i)
        by_issue.setdefault(r["issue_id"], []).append(i)
    negs = set()
    tries = 0
    while len(negs) < args.dups and tries < 5000:
        tries += 1
        i = rng.randrange(len(rows))
        if len(negs) % 2 == 0:
            cand = [j for j in by_dept_ward[(rows[i]["department"], rows[i]["ward"])]
                    if rows[j]["issue_id"] != rows[i]["issue_id"]]
            kind = "near-miss: same department and ward, different issue"
        else:
            cand = [j for j in by_issue[rows[i]["issue_id"]] if rows[j]["ward"] != rows[i]["ward"]]
            kind = "near-miss: same issue, different ward"
        if not cand:
            continue
        j = rng.choice(cand)
        key = (min(i, j), max(i, j), kind)
        if key[:2] in {k[:2] for k in negs}:
            continue
        negs.add(key)
    for i, j, kind in sorted(negs):
        pairs.append((ids[i], ids[j], 0, kind))
    with open(out / "duplicate_pairs.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id_a", "id_b", "is_duplicate", "note"])
        w.writerows(pairs)

    # summary
    from collections import Counter
    print(f"wrote {len(shuffled)} petitions to {out / 'train.csv'} (seed {args.seed})")
    print("language  :", dict(Counter(r["language"] for r in shuffled)))
    print("department:", dict(Counter(r["department"] for r in shuffled)))
    print("urgency   :", dict(Counter(r["urgency"] for r in shuffled)))
    print(f"pairs     : {sum(1 for p in pairs if p[2] == 1)} duplicates, {sum(1 for p in pairs if p[2] == 0)} near-miss negatives")


if __name__ == "__main__":
    main()
