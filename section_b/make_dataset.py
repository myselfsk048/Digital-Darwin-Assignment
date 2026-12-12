"""Builds the synthetic Hinglish complaint dataset (train 1,600 / val 220 / test 220) with a fixed seed.

    python make_dataset.py

How the data is made: hand-written sentence templates (English and Hinglish) are combined with random entities
(order ids, products, cities, amounts). Because each label is *inserted* into the text, the label is correct by
construction. To make the evaluation honest, ~20% of every template pool and of the products/cities are reserved:
they never appear in train, but appear in about half of the val/test rows, so val/test contain wording and entities the
model has not seen. Output: data/train.jsonl, data/val.jsonl, data/test.jsonl
"""
import json
import random
from pathlib import Path

HERE = Path(__file__).parent / "data"
INTENTS = ["late_delivery", "missing_item", "damaged_item", "wrong_item", "refund_status", "payment_issue", "cancel_order", "other"]
SIZES = {"train": 1600, "val": 220, "test": 220}
P_HINGLISH = 0.40

# ----------------------------------------------------------------------------------- entities
PRODUCTS = ["Amul Taaza milk", "Tata Salt", "Aashirvaad atta 5kg", "Surf Excel detergent", "Maggi noodles", "Parle-G biscuits",
            "Fortune sunflower oil", "basmati rice", "fresh paneer", "brown bread", "farm eggs", "Dettol handwash", "Tata Tea Gold",
            "Nescafe coffee", "Kissan ketchup", "Britannia cake", "onions 2kg", "tomatoes", "Amul butter", "Colgate toothpaste",
            "doodh ka packet", "aata", "chawal", "dahi", "paneer", "sabzi ka bag", "aloo", "cheeni", "namak", "tel ki bottle",
            "ande", "chai patti", "toor dal", "dhaniya", "kele", "Real juice", "Lays chips", "Dove soap", "Harpic", "Vim bar",
            "ice cream tub", "Mother Dairy curd", "mustard oil", "poha", "sooji"]
CITIES = ["Pune", "Mumbai", "Nagpur", "Nashik", "Thane", "Bengaluru", "Hyderabad", "Chennai", "Delhi", "Gurugram", "Noida", "Jaipur",
          "Ahmedabad", "Surat", "Indore", "Bhopal", "Lucknow", "Kolkata", "Kochi", "Chandigarh", "Vadodara", "Kolhapur",
          "Aurangabad", "Pimpri-Chinchwad", "Navi Mumbai", "Mysuru", "Coimbatore", "Patna", "Ranchi", "Raipur"]
GENERIC = {"en": ["a grocery item", "part of my order", "one item"],
           "hi": ["ek item", "kuch saaman", "groceries ka ek item"]}


def order_id(rng):
    n = rng.randint(1000, 99999)
    return rng.choice([f"SM{n:06d}", f"ORD-{n}", f"O{n}", f"SM-{rng.randint(2025, 2026)}-{n}", f"OD{n}{rng.randint(10, 99)}"])


def money(rng):
    value = rng.choice([rng.randint(49, 399), rng.randint(400, 1999), rng.randint(2000, 6500)])
    if rng.random() < 0.12:
        value = value + rng.choice([0.5, 0.25, 0.75, 0.99])
    shown = f"{value:,}" if rng.random() < 0.5 and value >= 1000 else (f"{value:g}")
    text = rng.choice([f"₹{shown}", f"Rs. {shown}", f"Rs {shown}", f"INR {shown}", f"{shown} rupees", f"{shown} rupaye", f"₹ {shown}"])
    return text, (int(value) if float(value).is_integer() else float(value))


# ----------------------------------------------------------------------------------- sentence templates
# core[intent][tone][lang]: the main complaint. {p} = product (or a generic phrase when there is no product)
CORE = {
 "late_delivery": {
  "neg": {"en": ["My delivery is hours late and nobody is telling me anything.", "The delivery was supposed to come in 30 minutes but it still has not reached me.",
                 "Your rider has been 'five minutes away' for the past two hours, this is ridiculous.", "I waited the whole evening and {p} never arrived on time.",
                 "Once again the order is badly delayed and the app keeps showing the same status.", "It's been almost 3 hours since I ordered {p} and there is no update.",
                 "This is the third time this month that my groceries have come very late.", "The slot I selected was 6-8 PM, it is now past 10 and nothing has come."],
          "hi": ["Mera order bahut late ho gaya hai aur koi kuch bata nahi raha.", "Delivery 30 minute me aani thi par abhi tak pahunchi hi nahi.",
                 "Rider do ghante se 'bas pahunch raha hoon' bol raha hai, ye kya majaak hai.", "Poori shaam wait kiya par {p} time par aaya hi nahi.",
                 "Phir se order itna der se aa raha hai aur app me wahi purana status dikh raha hai.", "{p} order kiye hue 3 ghante ho gaye, abhi tak koi update nahi.",
                 "Is mahine teesri baar delivery itni late hui hai.", "Maine 6-8 baje ka slot liya tha, ab 10 baj gaye hain aur kuch nahi aaya."]},
  "neu": {"en": ["My order has not been delivered yet although the slot has passed.", "Could you tell me when {p} will be delivered? It is running behind schedule.",
                 "The delivery looks delayed by about an hour, I would like an update.", "I am still waiting for my order and the tracking has not moved."],
          "hi": ["Mera order abhi tak deliver nahi hua, slot nikal gaya hai.", "Kya aap bata sakte hain {p} kab tak aayega? Thoda der ho rahi hai.",
                 "Delivery lagbhag ek ghanta late lag rahi hai, update chahiye.", "Abhi tak order ka wait kar raha hoon aur tracking aage nahi badh rahi."]}},
 "missing_item": {
  "neg": {"en": ["{p} was missing from my delivery even though I was charged for it.", "I opened the bag and {p} is simply not there, how does this keep happening?",
                 "Half of my order came but {p} was left out completely.", "You people packed everything except {p}, and I need it for dinner tonight.",
                 "Again an item is missing, this time it is {p}, very careless packing."],
          "hi": ["Mere delivery me {p} nahi aaya jabki uske paise liye gaye hain.", "Bag kholkar dekha to {p} hai hi nahi, ye baar baar kyun hota hai?",
                 "Aadha order aaya par {p} bilkul chhoot gaya.", "Sab pack kar diya bas {p} bhool gaye, aur mujhe aaj raat ke liye chahiye tha.",
                 "Phir se ek item missing hai, is baar {p}, packing me bahut laparwahi hai."]},
  "neu": {"en": ["One item seems to be missing from my order: {p}.", "I received my groceries but {p} was not in the bag, please check.",
                 "I think {p} was not packed in my delivery, could you look into it?", "My bag was short by one product, namely {p}."],
          "hi": ["Mere order me ek item missing lag raha hai: {p}.", "Saaman mil gaya par {p} bag me nahi tha, please check kijiye.",
                 "Lagta hai {p} pack hi nahi hua, aap dekh sakte hain?", "Bag me ek cheez kam thi, yaani {p}."]}},
 "damaged_item": {
  "neg": {"en": ["{p} arrived completely damaged and leaking all over the other items.", "The packaging of {p} was torn and the product was spoiled, I can't use it.",
                 "I got {p} but it was already expired and smelling bad, disgusting.", "{p} was crushed and broken when I opened the bag, terrible handling.",
                 "The seal of {p} was open and half of it had spilled."],
          "hi": ["{p} bilkul kharab haalat me aaya aur baaki saaman par bhi leak ho gaya.", "{p} ki packing phati hui thi aur cheez kharab thi, use nahi kar sakta.",
                 "{p} mila par wo expire ho chuka tha aur badbu aa rahi thi, bahut ganda.", "Bag kholte hi {p} toota hua mila, delivery wale ne bahut kharab handle kiya.",
                 "{p} ka seal khula hua tha aur aadha gir chuka tha."]},
  "neu": {"en": ["{p} that I received seems to be damaged, I have a photo if needed.", "There is a crack in {p} and I would like to report it.",
                 "I noticed {p} is past its expiry date, please advise what to do.", "The pack of {p} was dented and a bit opened."],
          "hi": ["Jo {p} mila hai wo damaged lag raha hai, photo bhi hai mere paas.", "{p} me crack hai, isko report karna chahta hoon.",
                 "{p} ki expiry date nikal chuki hai, kya karna chahiye bataiye.", "{p} ka pack pichka hua aur thoda khula hua tha."]}},
 "wrong_item": {
  "neg": {"en": ["I ordered {p} but you delivered something completely different, how careless.", "Instead of {p} I received another brand altogether, this is unacceptable.",
                 "Wrong item again! I asked for {p} and got a totally different product.", "The bag had somebody else's things, not {p} that I paid for."],
          "hi": ["Maine {p} order kiya tha par aapne bilkul alag cheez bhej di, kitni laparwahi.", "{p} ki jagah doosra brand aa gaya, ye bilkul theek nahi hai.",
                 "Phir galat item! Maine {p} manga tha aur kuch aur hi mila.", "Bag me kisi aur ka saaman tha, mera {p} nahi tha jiske paise diye."]},
  "neu": {"en": ["I think I got the wrong product, I had ordered {p}.", "The item delivered does not match my order, I selected {p}.",
                 "There seems to be a mix-up, {p} was what I wanted but a different item came.", "Please check, I received a different variant than {p}."],
          "hi": ["Lagta hai galat product aa gaya, maine {p} order kiya tha.", "Jo item aaya wo mere order se match nahi karta, maine {p} chuna tha.",
                 "Kuch mix-up hua hai, mujhe {p} chahiye tha par alag item aaya.", "Please check kijiye, {p} ki jagah dusra variant mila."]}},
 "refund_status": {
  "neg": {"en": ["I was promised a refund days ago and the money has still not come back.", "Where is my refund? Support keeps saying 'in process' and nothing happens.",
                 "It has been over a week and my refund for {p} is still pending, this is not fair.", "I raised a refund request long back, no money, no reply."],
          "hi": ["Kai din pehle refund ka wada kiya tha aur paisa abhi tak wapas nahi aaya.", "Mera refund kahan hai? Support bas 'in process' bolta hai aur kuch hota nahi.",
                 "Ek hafte se zyada ho gaya, {p} ka refund abhi bhi pending hai, ye sahi nahi hai.", "Refund request bahut pehle dali thi, na paisa aaya na reply."]},
  "neu": {"en": ["Could you please tell me the status of my refund?", "I would like to know when the refund for {p} will reach my account.",
                 "Just checking whether my refund has been processed yet.", "What is the current status of the refund I requested?"],
          "hi": ["Kripya mere refund ka status bata dijiye.", "Mujhe jaanna hai ki {p} ka refund kab tak account me aayega.",
                 "Bas check kar raha hoon ki mera refund process hua ya nahi.", "Jo refund maine manga tha uska abhi kya status hai?"]},
  "pos": {"en": ["Thanks for the quick help earlier, I just wanted to confirm the status of my refund.", "Great service so far! Could you tell me when the refund will be credited?"],
          "hi": ["Pehle ki madad ke liye shukriya, bas refund ka status confirm karna tha.", "Ab tak ki service badhiya hai! Refund kab credit hoga bata dijiye."]}},
 "payment_issue": {
  "neg": {"en": ["My payment failed but the money got deducted from my account, and the order did not go through.", "I was charged twice for the same order and nobody is responding.",
                 "The UPI payment shows success on my bank app but your app says payment pending, this is a mess.", "Money was debited yet there is no order in my history, very worrying."],
          "hi": ["Mera payment fail ho gaya par account se paise kat gaye, order bhi place nahi hua.", "Ek hi order ke liye do baar paise kate hain aur koi jawab nahi de raha.",
                 "Bank app me UPI payment successful dikh raha hai par aapka app 'pending' bol raha hai, bahut gadbad hai.", "Paise debit ho gaye par order history me kuch nahi hai, tension ho rahi hai."]},
  "neu": {"en": ["I have a payment problem, the transaction went through but the order shows unpaid.", "Can you check my payment? The card was charged but I did not get a confirmation.",
                 "There seems to be a duplicate transaction on my card for this purchase.", "My wallet balance was reduced but the payment is not reflected."],
          "hi": ["Payment ki problem hai, transaction ho gaya par order unpaid dikha raha hai.", "Mera payment check kar sakte hain? Card se paise kate par confirmation nahi mila.",
                 "Is purchase ke liye card par duplicate transaction dikh raha hai.", "Wallet balance kam ho gaya par payment reflect nahi hua."]}},
 "cancel_order": {
  "neg": {"en": ["I want to cancel this order immediately, it is already too late and I am fed up of waiting.", "Cancel my order right now! I cannot keep waiting like this.",
                 "Please cancel it, I am done with your delays and I do not want the delivery anymore."],
          "hi": ["Mujhe ye order abhi cancel karna hai, bahut der ho gayi aur main wait karke thak gaya.", "Mera order abhi cancel karo! Main aise intezaar nahi kar sakta.",
                 "Cancel kar dijiye, aapki deri se tang aa gaya hoon, ab delivery nahi chahiye."]},
  "neu": {"en": ["I would like to cancel my order, I placed it by mistake.", "Please cancel the order for {p}, I no longer need it.", "Can I still cancel my order? The plan changed.",
                 "Kindly cancel this order and refund the amount to my original payment method."],
          "hi": ["Main apna order cancel karna chahta hoon, galti se place ho gaya tha.", "{p} wala order cancel kar dijiye, ab zaroorat nahi hai.",
                 "Kya main abhi bhi order cancel kar sakta hoon? Plan badal gaya.", "Please ye order cancel karke paisa original payment method me wapas bhej dijiye."]},
  "pos": {"en": ["Thanks for the usual great service, but I need to cancel this order as I am travelling.", "Love your app, however please cancel my order since I will be out of town."],
          "hi": ["Hamesha ki tarah achhi service ke liye shukriya, par order cancel karna hai kyunki main bahar ja raha hoon.", "App bahut pasand hai, bas order cancel kar dijiye kyunki main shehar se bahar hoon."]}},
 "other": {
  "neg": {"en": ["Your delivery executive was very rude to me today and I want to report it.", "The app keeps crashing whenever I try to apply a coupon, please fix this.",
                 "Prices on the app are higher than in the store, this feels like cheating.", "Customer support never picks up my calls, terrible experience overall."],
          "hi": ["Aaj aapke delivery wale ne mujhse bahut badtameezi se baat ki, main report karna chahta hoon.", "Coupon lagate hi app crash ho jata hai, please isko theek kijiye.",
                 "App par daam store se zyada hain, ye to loot jaisa lagta hai.", "Customer support meri call uthata hi nahi, overall experience bahut kharab."]},
  "neu": {"en": ["Do you deliver to my area, and what are the delivery charges?", "How can I change the phone number linked to my account?",
                 "I wanted to know if you have a membership plan with free delivery.", "What are your delivery timings on Sundays?"],
          "hi": ["Kya aap mere area me deliver karte hain, aur delivery charge kitna hai?", "Mere account se jude phone number ko kaise badal sakte hain?",
                 "Mujhe jaanna tha ki kya aapke paas free delivery wala membership plan hai.", "Ravivaar ko aapki delivery ka time kya rehta hai?"]},
  "pos": {"en": ["I just wanted to say your delivery guy was super polite and everything was fresh.", "Great app and very quick delivery, keep it up!",
                 "Thank you for the amazing service, my family loves the fresh vegetables.", "Excellent experience, the packaging was neat and the rider was friendly."],
          "hi": ["Bas ye kehna tha ki aapka delivery wala bahut tameez se pesh aaya aur sab kuch fresh tha.", "Mast app hai aur delivery bhi bahut fast, aise hi chalte rahiye!",
                 "Shandaar service ke liye dhanyavaad, mere ghar walon ko fresh sabzi bahut pasand aayi.", "Bahut badhiya experience raha, packing saaf thi aur rider bhi achha tha."]}},
}

OPENERS = {"en": ["Hello team,", "Hi,", "Good evening.", "Hello Saathi Mart support,", "Dear support,", "Hey,", "To whom it may concern,", "Namaste,"],
           "hi": ["Hello team,", "Namaste,", "Hi support,", "Arre bhai suno,", "Sir/madam,", "Hello,", "Bhaiya,", "Dear team,"]}
DETAIL = {
 "product": {"en": ["I am writing about {v}.", "This concerns the {v} in my order.", "The product in question is {v}.", "It is about {v}."],
             "hi": ["Mera issue {v} ke baare me hai.", "Ye {v} ke saath hua hai.", "Baat {v} ki ho rahi hai.", "Ye {v} ke bare me hai."]},
 "order": {"en": ["My order id is {v}.", "Order number: {v}.", "The order ({v}) was placed this morning.", "Ref no. {v}.", "It is order {v} in your app.",
                  "Booking reference {v}.", "Please look at {v}."],
           "hi": ["Mera order id {v} hai.", "Order number {v} tha.", "Order {v} ke baare me likh raha hoon.", "Ref no. {v} hai.", "App me order {v} dikh raha hai.",
                  "Booking reference {v} hai.", "Zara {v} dekh lijiye."]},
 "city": {"en": ["I live in {v}.", "The delivery address is in {v}.", "I am based in {v}.", "This was for my flat in {v}.", "Ordering from {v}."],
          "hi": ["Main {v} me rehta hoon.", "Delivery address {v} ka hai.", "Main {v} se hoon.", "Ye mere {v} wale flat ke liye tha.", "{v} se order kiya tha."]},
 "amount": {"neg_pay": {"en": ["{v} was deducted from my account.", "I was charged {v}.", "The amount of {v} left my bank."],
                        "hi": ["Mere account se {v} kat gaye.", "Mujhse {v} charge kiye gaye.", "Bank se {v} nikal gaye."]},
            "paid": {"en": ["I paid {v} for it.", "The bill was {v}.", "Total value of the order was {v}.", "It cost me {v}."],
                     "hi": ["Iske liye maine {v} diye the.", "Bill {v} ka tha.", "Order ki total keemat {v} thi.", "Mujhe ye {v} ka pada."]}},
 "noise": {"en": ["I ordered 2 packets in total.", "I have been your customer for 3 years.", "My phone number ends with 4521.", "It was for a family of 5."],
           "hi": ["Maine total 2 packet order kiye the.", "Main 3 saal se aapka customer hoon.", "Mera phone number 4521 par khatam hota hai.", "Ye 5 logon ke parivar ke liye tha."]},
 "noise_neg": {"en": ["It was supposed to come in 30 minutes.", "This was the 2nd time this week.", "I called support at 8 PM."],
               "hi": ["Ye 30 minute me aana tha.", "Is hafte ye doosri baar hua.", "Maine raat 8 baje support ko call kiya tha."]},
}
BACKSTORY = {   # tone-neutral filler: allowed in every message
 "en": ["I have been ordering from you for a long time and usually things go smoothly.", "I had planned to cook a special dinner for my family tonight.",
        "We have guests coming over this weekend so I needed everything on time.", "I work from home and cannot step out to buy things.",
        "My parents are elderly and depend on this delivery.", "I placed the order using the app during my lunch break.",
        "I have attached screenshots in the app chat in case you need them."],
 "hi": ["Main kaafi time se aapse order kar raha hoon aur aam taur par sab theek rehta hai.", "Aaj raat ghar me khaas khana banana tha.",
        "Is weekend mehmaan aa rahe hain isliye sab time par chahiye tha.", "Main ghar se kaam karta hoon, bahar jaa nahi sakta.",
        "Mere mummy papa bujurg hain aur isi delivery par nirbhar hain.", "Maine lunch break me app se order kiya tha.",
        "App chat me screenshots bhi daal diye hain agar zaroorat ho to."]}
BACKSTORY_NEG = {   # frustrated-sounding filler: only used in messages whose sentiment is negative
 "en": ["I even took a day off just to be at home for the delivery.", "Last week I had a similar experience as well.",
        "I recommended your app to my neighbours a few months ago, so this is embarrassing.", "I tried calling the helpline but the line kept going busy.",
        "My kids were waiting for their breakfast because of this."],
 "hi": ["Maine delivery ke liye chhutti tak li thi.", "Pichhle hafte bhi aisa hi kuch hua tha.",
        "Maine kuch mahine pehle padosiyon ko bhi aapka app suggest kiya tha, ab sharm aa rahi hai.", "Helpline par call kiya par line baar baar busy aa rahi thi.",
        "Bachche subah ke nashte ka wait kar rahe the isi wajah se."]}
CLOSER = {
 "neg": {"en": ["This is really disappointing.", "Very poor service, I am extremely frustrated.", "Worst experience, fix this now!", "I am very upset about this.", "Not acceptable at all."],
         "hi": ["Bahut bura experience raha.", "Ye bilkul galat hai, jaldi solve karo.", "Bahut gussa aa raha hai.", "Is baar bahut niraash hoon.", "Ye bardasht nahi hoga."]},
 "neu": {"en": ["Please check and let me know.", "Kindly update me on this.", "Let me know what can be done.", "Awaiting your reply.", "Thank you for looking into it."],
         "hi": ["Please check karke bataiye.", "Is par update dijiye.", "Kya kar sakte hain bata dijiye.", "Aapke jawab ka intezaar hai.", "Dekhne ke liye shukriya."]},
 "pos": {"en": ["Thanks a lot, you guys are great!", "Really appreciate the help.", "Loved the service otherwise, thank you!", "Keep up the good work."],
         "hi": ["Bahut shukriya, aapki service badhiya hai!", "Madad ke liye dhanyavaad.", "Baaki service mast hai, thanks!", "Aise hi achha kaam karte rahiye."]}}

SENTIMENT_P = {"late_delivery": (.8, .2, 0), "missing_item": (.8, .2, 0), "damaged_item": (.8, .2, 0), "wrong_item": (.8, .2, 0),
               "payment_issue": (.75, .25, 0), "refund_status": (.45, .45, .10), "cancel_order": (.35, .6, .05), "other": (.25, .4, .35)}
FIELD_P = {  # chance that order_id, product, city, amount are present
    "late_delivery": (.75, .35, .3, .15), "missing_item": (.8, .95, .3, .25), "damaged_item": (.75, .95, .3, .3),
    "wrong_item": (.75, .9, .3, .25), "refund_status": (.85, .3, .25, .6), "payment_issue": (.6, .1, .25, .95),
    "cancel_order": (.85, .5, .25, .25), "other": (.15, .15, .35, .05)}


# ----------------------------------------------------------------------------------- building a row
def pick(rng, pool, split, p_heldout=0.5):
    """Last 20% of a pool is held out of train: val/test use it about half of the time."""
    k = max(1, round(len(pool) * 0.2))
    seen, heldout = pool[:-k], pool[-k:]
    return rng.choice(heldout if split != "train" and rng.random() < p_heldout else seen)


def noisy(rng, text):
    """Light real-world noise on non-label text: lowercase, dropped punctuation, small typos."""
    if rng.random() < 0.5:
        text = text.lower()
    if rng.random() < 0.4:
        text = text.rstrip(".!") + rng.choice(["", "!!", "...", " pls"])
    if rng.random() < 0.15 and len(text) > 8:
        i = rng.randrange(1, len(text) - 2)
        text = text[:i] + text[i + 1] + text[i] + text[i + 2:]
    return text


def build_row(rng, intent, split):
    lang = "hi" if rng.random() < P_HINGLISH else "en"
    sentiment = rng.choices(["negative", "neutral", "positive"], SENTIMENT_P[intent])[0]
    tone = {"negative": "neg", "neutral": "neu", "positive": "pos"}[sentiment]
    p_order, p_prod, p_city, p_amount = FIELD_P[intent]
    out = {"intent": intent, "sentiment": sentiment, "order_id": None, "product_name": None, "city": None, "amount_inr": None}
    if rng.random() < p_order:
        out["order_id"] = order_id(rng)
    if rng.random() < p_prod:
        out["product_name"] = pick(rng, PRODUCTS, split, 0.4)
    if rng.random() < p_city:
        out["city"] = pick(rng, CITIES, split, 0.4)
    amount_text = None
    if rng.random() < p_amount:
        amount_text, out["amount_inr"] = money(rng)

    core = pick(rng, CORE[intent][tone][lang], split).replace("{p}", out["product_name"] or rng.choice(GENERIC[lang]))
    parts = []                                    # (text, is_label_text)
    if rng.random() < 0.5:
        parts.append((pick(rng, OPENERS[lang], split), False))
    details = []
    if out["product_name"] and out["product_name"] not in core:       # the label must always be present in the text
        details.append(pick(rng, DETAIL["product"][lang], split).replace("{v}", out["product_name"]))
    if out["order_id"]:
        details.append(pick(rng, DETAIL["order"][lang], split).replace("{v}", out["order_id"]))
    if out["city"]:
        details.append(pick(rng, DETAIL["city"][lang], split).replace("{v}", out["city"]))
    if amount_text:
        kind = "neg_pay" if intent == "payment_issue" else "paid"
        details.append(pick(rng, DETAIL["amount"][kind][lang], split).replace("{v}", amount_text))
    if rng.random() < 0.35:                       # a number that is NOT an amount, so the model must understand context
        details.append(pick(rng, DETAIL["noise"][lang] + (DETAIL["noise_neg"][lang] if tone == "neg" else []), split))
    rng.shuffle(details)
    before = details[: rng.randint(0, 1)]
    after = details[len(before):]
    sentences = before + [core] + after + [pick(rng, CLOSER[tone][lang], split)]
    target = int(rng.triangular(30, 112, 60))                      # lengths spread over the 30-120 word range
    for _ in range(6):
        extra = pick(rng, BACKSTORY[lang] + (BACKSTORY_NEG[lang] if tone == "neg" else []), split)
        if len(" ".join(sentences).split()) + len(extra.split()) + (len(parts) and 2) > min(target, 116) or extra in sentences:
            break
        sentences.insert(rng.randint(0, len(sentences) - 1), extra)
    text_parts = [(s, any(v and str(v) in s for v in (out["order_id"], out["product_name"], out["city"], amount_text))) for s in sentences]
    noise_on = rng.random() < 0.3
    final = [s if (is_label or not noise_on) else noisy(rng, s) for s, is_label in text_parts]
    text = " ".join(([parts[0][0]] if parts else []) + final)
    # keep within 30-120 words: pad with a neutral extra detail, or drop it if too long
    while len(text.split()) < 30:
        text += " " + pick(rng, BACKSTORY[lang], split)
    return {"input": text.strip(), "output": out}, lang


def main():
    HERE.mkdir(exist_ok=True)
    rng = random.Random(2026)
    seen_texts = set()
    for split, size in SIZES.items():
        rows, hinglish = [], 0
        while len(rows) < size:
            intent = INTENTS[len(rows) % len(INTENTS)] if rng.random() < 0.6 else rng.choice(INTENTS)
            row, lang = build_row(rng, intent, split)
            words = len(row["input"].split())
            if row["input"] in seen_texts or not 30 <= words <= 120:
                continue
            seen_texts.add(row["input"])
            hinglish += lang == "hi"
            rows.append({"id": f"{split}-{len(rows) + 1:04d}", **row})
        with open(HERE / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{split}: {len(rows)} rows, {hinglish / len(rows):.0%} Hinglish-template rows")


if __name__ == "__main__":
    main()
