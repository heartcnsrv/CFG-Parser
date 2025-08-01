import nltk
from nltk import CFG, word_tokenize
from nltk.parse import ChartParser


def get_bugkalot_grammar():
    return CFG.fromstring("""
    S -> Greeting | NP VP | VP NP | NP VP NP | Pronoun VP | VP Pronoun | NP QuestionMarker | VP QuestionMarker | Question | Interjection | S PUNCT
    NP -> Pronoun | Noun | Adj Noun | Det Noun | Pronoun Noun | Noun Noun | NP PP
    VP -> Verb | Verb NP | Adv VP | VP Adv | Verb Verb NP | Verb Adj | Verb Pronoun | Verb Verb | VP PP
    PP -> Prep NP

    # Sentence Types
    Question -> WH VP | WH Aux NP | WH Aux Pronoun | WH Aux Pronoun VP | WH VP PUNCT | Aux NP VP PUNCT | Aux Pronoun VP PUNCT | WH Noun QuestionMarker | WH Verb Pronoun QuestionMarker | Aux Pronoun Verb QuestionMarker
    Greeting -> Adj Noun | Noun
    Interjection -> Interj | Interj QuestionMarker

    # Parts of Speech 
    Pronoun -> "avan" | "ko" | "ngaden" | "mo" | "kan" | "zo" | "ka" | "egap" | "po" | "ta" | "maben" | "ito" | "awana" | "mok" | "ang" | "o" | "koy" | "seka" | "se" | "siyayde" | "sayde" | "sayto" | "sayman" | "man" | "kad" | "bet" | "kon" | "takappo" | "kopa" | "yo" | "mi" | "nika" | "nawa" | "si" | "elag" | "kewa" | "diyot" | "ta-gang" | "me-a-tog" | "me" | "wa'wa" | "ekag" | "en" | "keta" | "oge" | "pon" | "to" | "pigey" | "oto" | "ottoy" | "ya" | "taka" | "no" | "iton" | "nod" | "pan" | "tak" | "emin" | "mad" | "a" | "wak" | "kak" | "ki" | "moy" | "demi" | "non" | "benawa" | "nito" | "itan" | "iton" | "logad" | "lugad"

    Noun -> "togap" | "magu" | "maze" | "name" | "taon" | "abung" | "bugkalot" | "katan-agem" | "salamat" | "paalam" | "police" | "money" | "directions" | "tiyan" | "kinan" | "kumusta" | "sister/brother" | "food" | "stomach" | "tedak" | "pilak" | "pulet" | "dapaten" | "logad" | "gana-ganam" | "pamasa'e" | "kilo" | "iya" | "eget" | "tan" | "bangon" | "dek" | "odat" | "paki" | "oge" | "madewep" | "makedep" | "benawa" | "turn" | "pamasa'e" | "way" | "clothes" | "head" | "fare" | "questions" | "rice" | "place" | "things" | "year" | "vehicle" | "agdek" | "pakebegey" | "aman" | "maman" | "matedak" | "turn"

    Verb -> "na" | "bezaan" | "entongoy" | "obeza" | "opo" | "ebegem" | "itanong" | "kayat" | "pede" | "tawegen" | "mapenggem" | "masakit" | "nauyegak" | "enpedeg" | "a-aduy" | "nagiyalat" | "owe" | "kita" | "naitawtawak" | "itodom" | "gamak" | "kailangan" | "nema" | "mategedteged" | "opom" | "ampoy" | "itognod" | "tognoden" | "nagae" | "ta" | "endengge" | "kenmita" | "agkipa" | "begem" | "annawed" | "taggekot" | "mangaden" | "kamo" | "natagew" | "aadaey" | "napaa" | "owed" | "eman" | "idap" | "peppeg" | "gama-gamak" | "mateged" | "naamoy" | "ikkegat" | "beyan" | "maki-opo" | "egapen" | "gawen" | "napampa-en" | "egapa" | "man-taggat" | "sibe-yek" | "otakkit" | "wadebet" | "eketaam" | "mankapi" | "oden" | "inilit" | "ge-gemna" | "pegey" | "teged" | "akag" | "agkin" | "en-opo-opo" | "peppedek" | "wadebbet" | "engan" | "tagewen" | "opeya" | "ottakit" | "kade-an" | "eyap" | "nay" | "aman" | "katakilitan" | "eppegen" | "penen" | "emmbugkalot" | "mad" | "kesi" | "nito" | "pakebegey" | "enggoto" | "me-idgew" | "opezen" | "nong-o" | "ketak" | "madewep" | "tama" | "paki" | "kinan" | "oto" | "olikey" | "adugim" | "gawa-ganam" | "inadok" | "osadap" | "nay" | "katakilitan" | "odat" | "adek"

    Adj -> "opeyan" | "opeya" | "opiyyala" | "obe-beya" | "emin" | "osadap" | "sibe-yek" | "mapia" | "nabayag" | "dakel" | "masakit" | "nagiyalat" | "otakkip" | "masin" | "olikey" | "tama" | "mateged" | "ge-gemna" | "me-idgew" | "kinan" | "ma" | "a-aduy" | "mad" | "pegey"

    Adv -> "kisi" | "pegen" | "owe" | "man" | "awan" | "keta" | "later" | "pay" | "laeng" | "met" | "bet" | "legem" | "nito" | "mad uwe" | "pa" | "egkapa" | "wadetton" | "mateged" | "ngo" | "kad" | "pon" | "ya" | "pan" | "no" | "nika" | "to-togap" | "ki" | "yo" | "nawa" | "peza" | "se'e" | "oge" | "koy" | "mok" | "nu" | "demi" | "kesi" | "nito" | "non"

    Prep -> "non" | "ma" | "di" | "nu" | "ni" | "nod" | "mad" | "iya"

    Det -> "a" | "poy" | "ma" | "en" | "ang" | "tan" | "ito" | "iton" | "ottoy"

    Interj -> "annawed" | "kumusta" | "salamat" | "paalam"

    QuestionMarker -> "bet" | "?"

    PUNCT -> "." | "!" | "?" | ","

    WH -> "ngaden" | "pegen" | "pigey" | "ottoy" | "kade-an" | "nong-o" | "annawed" | "pegey"

    Aux -> "obeza" | "pede" | "kayat" | "nagae" | "ma" | "nema" | "eman" | "en" | "gamak" | "kailangan" | "ampoy" | "awana" | "oto" | "owe" | "kita" | "kade-an"
    """)

def get_english_grammar():
    return CFG.fromstring("""
    S -> NP VP | NP VP PUNCT | Greeting | Greeting PUNCT | NP | Question | Question PUNCT
    NP -> Adj Noun | Pronoun | Noun | Adj Pronoun | Pronoun Noun | Det Noun
    VP -> Verb | Verb NP | Verb Adj | Adv Verb | Verb Adv | Verb Pronoun | AuxNeg Verb | Verb Prep NP
    Question -> WH VP | WH Aux NP | WH Aux Pronoun | WH Aux Pronoun VP | WH VP PUNCT | Aux NP VP PUNCT | Aux Pronoun VP PUNCT
    AuxNeg -> Aux "n't"
    Pronoun -> "i" | "you" | "your" | "it" | "me" | "this" | "that" | "what" | "my" | "they" | "there" | "we" | "us" | "where"
    Det -> "a" | "the" | "this" | "that" | "these" | "those"
    Noun -> "morning" | "afternoon" | "evening" | "name" | "year" | "vehicle" | "hello" | "sister/brother" | "food" | "stomach" | "directions" | "money" | "police" | "bugkalot" | "place" | "thing" | "kilo" | "rice" | "legs" | "head" | "house" | "luggage" | "kilograms" | "child" | "children" | "something"
    Verb -> "want" | "need" | "know" | "speak" | "say" | "see" | "give" | "love" | "are" | "is" | "am" | "do" | "can" | "order" | "like" | "don't" | "live" | "check" | "hurts" | "eat" | "go" | "get up" | "feeling" | "buy" | "try" | "rest" | "ate" | "lost" | "return" | "ask" | "take" | "arrive" | "sleep" | "have" | "understand" | "bring" | "cook" | "find" | "wake" | "stand" | "sit" | "come" | "make" | "put" | "wait" | "show"
    Adj -> "good" | "beautiful" | "nice" | "old" | "new" | "happy" | "later" | "smart" | "all" | "delicious" | "married" | "ugly" | "not feeling" | "lost" | "sore" | "salty" | "young"
    Adv -> "again" | "now" | "very" | "really" | "how" | "just" | "already" | "well" | "there" | "not" | "still" | "also" | "here" | "soon" | "early" | "tomorrow" | "today"
    Greeting -> "hello" | "hi" | "goodbye" | "bye" | "thanks" | "thank" | "you"
    Prep -> "to" | "from" | "with" | "in" | "on" | "at" | "by" | "of" | "for"
    WH -> "how" | "what" | "when" | "where" | "who" | "why" | "how many" | "how much"
    Aux -> "do" | "does" | "did" | "are" | "is" | "am" | "can" | "could" | "will" | "would"
    PUNCT -> "." | "!" | "?" | ","
    """)

# --- Dictionaries ---

bugkalot_pronouns = {
    "ko": "i", "mo": "your", "kan": "you", "zo": "you", "ka": "you",
    "kopa": "me", "ito": "this",
    "ngaden": "what",
    "maben": "me", "egap": "you", "ta": "i",
    "mok": "well",
    "o": "you", "koy": "i",
    "seka": "you", "se": "you", "siyayde": "they", "sayde": "they",
    "sayto": "this", "sayman": "that", "man": "there",
    "kad": "there",
    "kon": "to buy",
    "takappo": "we",
    "yo": "your",
    "mi": "our", "nika": "you",
    "nawa": "me",
    "si": "he/she", "elag": "you", "kewa": "you", "diyot": "this",
    "ta-gang": "your", "me-a-tog": "this", "me": "this", "wa'wa": "child",
    "ekag": "ride",
    "en": "it/they/the",
    "keta": "later",
    "oge": "again",
    "pon": "still/you",
    "to": "it/this",
    "pigey": "how much",
    "oto": "that/it is",
    "ottoy": "that's/what",
    "ya": "this/only",
    "taka": "you",
    "no": "if/tomorrow",
    "iton": "this",
    "nod": "to/for",
    "pan": "still/never",
    "tak": "i",
    "emin": "all/everything",
    "mad": "that/go",
    "a": "me/a",
    "avan": "none"
}

bugkalot_adjectives = {
    "opeyan": "good", "opeya": "beautiful",
    "opiyyala": "nice", "obe-beya": "smart", "emin": "all",
    "osadap": "delicious", "sibe-yek": "married",
    "masakit": "hurts/painful",
    "nagiyalat": "ugly", "mapenggem": "not feeling",
    "otakkip": "sore", "masin": "salty",
    "olikey": "little/small",
    "tama": "right/correct",
    "mateged": "strong/very",
    "ge-gemna": "cold/good",
    "me-idgew": "hot",
    "kinan": "eaten",
    "ma": "beautiful/is",
    "mapia": "good",
    "nabayag": "long time",
    "dakel": "many/much"
}

bugkalot_nouns = {
    "togap": "morning", "magu": "afternoon", "maze": "evening",
    "kumusta": "hello", "name": "name",
    "taon": "year", "abung": "house/where", "bugkalot": "Bugkalot language/people",
    "katan-agem": "sibling", "salamat": "thank you", "paalam": "goodbye",
    "police": "police", "money": "money", "directions": "directions",
    "tiyan": "stomach", "kinan": "food",
    "sister/brother": "sibling",
    "food": "food",
    "stomach": "stomach",
    "tedak": "vehicle", "pilak": "money",
    "oge": "Bugkalot language/thing",
    "pulet": "police", "dapaten": "place/errand/busy-ness",
    "logad": "place", "gana-ganam": "food/things",
    "pamasa'e": "market/fare", "kilo": "kilo", "iya": "rice/of",
    "eget": "head/stomach",
    "tan": "that",
    "bangon": "get up",
    "dek": "child", "odat": "something",
    "paki": "request",
    "madewep": "help",
    "makedep": "head",
    "benawa": "way",
    # placeholder words
    "turn": "turn",
    "way": "way",
    "clothes": "clothes",
    "head": "head",
    "fare": "fare",
    "questions": "questions",
    "rice": "rice",
    "place": "place",
    "things": "things",
    "year": "year",
    "vehicle": "vehicle",
    "wa'wa": "child",
    "agdek": "clothes/vegetable",
    "ma": "thing/is",
    "pakebegey": "questions"
}

bugkalot_verbs = {
    "na": "don't", "bezaan": "know", "entongoy": "live", "obeza": "do",
    "opo": "speak", "ebegem": "say", "itanong": "ask", "kayat": "want",
    "pede": "can",
    "tawegen": "buy", "mapenggem": "not feeling",
    "masakit": "hurts/be painful",
    "nauyegak": "feeling", "enpedeg": "rest", "a-aduy": "ate/a lot",
    "nagiyalat": "are/be ugly",
    "owe": "go/again",
    "kita": "see/go",
    "naitawtawak": "am lost", "itodom": "give", "gamak": "want/like",
    "kailangan": "need", "nema": "is",
    "mategedteged": "return", "penen": "see",
    "emmbugkalot": "speak Bugkalot", "opom": "speak", "ampoy": "please/what",
    "itognod": "give/command", "tognoden": "give/order",
    "nagae": "have/can",
    "ta": "give/i",
    "endengge": "listen", "kenmita": "been", "agkipa": "like/can wait",
    "begem": "give/call",
    "annawed": "what!?/are/be sure",
    "taggekot": "sit/be careful", "mangaden": "name is/my name", "kamo": "come/hurry",
    "natagew": "live/hungry", "aadaey": "is there/busy", "napaa": "lost/thirsty",
    "owed": "go",
    "eman": "that/is",
    "idap": "sleep/be difficult", "peppeg": "put/try",
    "gama-gamak": "want/like very much",
    "mateged": "strong/correct/very",
    "tama": "correct/be right",
    "naamoy": "smell", "ikkegat": "hold/throw", "beyan": "give/know",
    "maki-opo": "may speak", "egapen": "get/look", "gawen": "do/check",
    "napampa-en": "happened/let me think",
    "egapa": "get/seen", "man-taggat": "cook/will change",
    "otakkit": "sore/hurts",
    "wadebet": "is there/have", "eketaam": "know/recommend",
    "mankapi": "make coffee/have coffee", "oden": "is there/rain",
    "inilit": "cook/hot",
    "ge-gemna": "good/cold",
    "pegey": "how much/is",
    "teged": "strong/take", "akag": "ride/leaves",
    "agkin": "not/be", "en-opo-opo": "speak/talk", "peppedek": "put/quiet",
    "wadebbet": "have", "engan": "eat",
    "tagewen": "live/buy",
    "opeya": "good/be good",
    "ottakit": "sore/hurts",
    "kade-an": "where/where are",
    "eyap": "get/look", "nay": "is", "aman": "father/love you",
    "katakilitan": "itchy/love", "eppegen": "hold/try",
    "mad": "go/that",
    "demi": "try/for",
    "kesi": "again/let's",
    "nito": "this/now",
    "enggoto": "go", "me-idgew": "hot/be hot",
    "opezen": "cook", "nong-o": "when",
    "ketak": "see",
    "madewep": "help",
    "kinan": "eat",
    "oto": "is that/is enough",
    "olikey": "small/be small",
    "adugim": "bring",
    "aden": "have/exist",
    "gawen kopa": "let me check",
    "inadok": "my/seen",
    "gawa-ganam": "food/it's your turn"
}

bugkalot_adverbs = {
    "kisi": "again",
    "owe": "again",
    "man": "there",
    "awan": "not",
    "keta": "later",
    "pon": "still",
    "ya": "this/only",
    "mad uwe": "go home/next time",
    "pa": "still/yet",
    "legem": "really/just",
    "nito": "now",
    "egkapa": "just a moment/cannot",
    "wadetton": "there is/here",
    "mateged": "very/right",
    "ngo": "now/let/go",
    "kad": "only/there",
    "pan": "still/never",
    "no": "if/tomorrow",
    "nika": "you",
    "to-togap": "early morning",
    "ki": "we/here",
    "yo": "you",
    "nawa": "now/me/directions",
    "peza": "here",
    "se'e": "here",
    "bet": "indeed/questionably",
    "later": "later",
    "pay": "yet/still",
    "laeng": "only/still",
    "met": "also/indeed",
    "oge": "again",
    "koy": "indeed/truly"
}

bugkalot_prepositions = {
    "non": "in",
    "ma": "at/on/is/beautiful/a/the",
    "di": "to/at",
    "nu": "if/in",
    "ni": "of"
}

bugkalot_determiners = {
    "a": "a/the",
    "poy": "the",
    "ma": "a/the",
    "en": "the/it/they",
    "ang": "my/the"
}

bugkalot_interjections = {
    "annawed": "really!?/what!?"
}

punctuations = {".": ".", "?": "?", "!": "!", ",": ","}

bugkalot_wh = {
    "ngaden": "what",
    "pegen": "how",
    "pigey": "how many/much",
    "ottoy": "what/that's",
    "kade-an": "where",
    "nong-o": "when",
    "annawed": "what!?"
}

bugkalot_aux = {
    "obeza": "do/does",
    "pede": "can",
    "kayat": "want to/would",
    "nagae": "can/have",
    "ma": "is/are",
    "nema": "is/are",
    "eman": "is/are",
    "en": "will/is/are/the"
}

bugkalot_word_dict = {
    **bugkalot_pronouns,
    **bugkalot_adjectives,
    **bugkalot_nouns,
    **bugkalot_verbs,
    **bugkalot_adverbs,
    **bugkalot_prepositions,
    **bugkalot_determiners,
    **bugkalot_interjections,
    **punctuations,
    **bugkalot_wh,
    **bugkalot_aux
}

# --- English to Bugkalot Dictionaries ---

english_pronouns = {v: k for k, v in bugkalot_pronouns.items()}
english_adjectives = {v: k for k, v in bugkalot_adjectives.items()}
english_nouns = {v: k for k, v in bugkalot_nouns.items()}
english_verbs = {v: k for k, v in bugkalot_verbs.items()}
english_adverbs = {v: k for k, v in bugkalot_adverbs.items()}
english_prepositions = {v: k for k, v in bugkalot_prepositions.items()}
english_determiners = {v: k for k, v in bugkalot_determiners.items()}
english_interjections = {v: k for k, v in bugkalot_interjections.items()}
english_wh = {v:k for k,v in bugkalot_wh.items()}
english_aux = {v:k for k,v in bugkalot_aux.items()}


english_word_dict = {
    **english_pronouns,
    **english_adjectives,
    **english_nouns,
    **english_verbs,
    **english_adverbs,
    **english_prepositions,
    **english_determiners,
    **english_interjections,
    **english_wh,
    **english_aux,
    **punctuations
}

english_pronouns = {v: k for k, v in bugkalot_pronouns.items()}
english_adjectives = {v: k for k, v in bugkalot_adjectives.items()}
english_nouns = {v: k for k, v in bugkalot_nouns.items()}
english_verbs = {v: k for k, v in bugkalot_verbs.items()}
english_adverbs = {v: k for k, v in bugkalot_adverbs.items()}
english_prepositions = {v: k for k, v in bugkalot_prepositions.items()}
english_wh = {v: k for k,v in bugkalot_wh.items()}
english_aux = {v: k for k,v in bugkalot_aux.items()}


english_word_dict = {**english_pronouns, **english_adjectives, **english_nouns,
                    **english_verbs, **english_adverbs, **english_prepositions,
                    **english_wh, **english_aux, **punctuations}


def parse_and_translate(sentence, source_lang):
    """
    Parses a sentence using CFG, translates it, and validates the translated sentence
    against the target language grammar.

    Args:
        sentence (str): The sentence to parse and translate.
        source_lang (str): The source language ('english' or 'bugkalot').

    Returns:
        tuple: (translated_sentence, source_parse_tree, target_parse_tree, grammar, is_valid)
               or (None, None, None, None, False) if parsing fails.
    """

    if source_lang.lower() == "english":
        source_grammar = get_english_grammar()
        target_grammar = get_bugkalot_grammar()
        translation_dict = english_word_dict # dictionary to translate English words to Bugkalot
    elif source_lang.lower() == "bugkalot":
        source_grammar = get_bugkalot_grammar()
        target_grammar = get_english_grammar()
        translation_dict = bugkalot_word_dict # dictionary to translate Bugkalot words to English
    else:
        raise ValueError("Invalid source language. Choose 'english' or 'bugkalot'.")

    source_parse_tree = parse_with_cfg(sentence, source_grammar)
    if source_parse_tree:
        translated_sentence, _, _ = translate_sentence(sentence, translation_dict)
        if translated_sentence:
            target_parse_tree = parse_with_cfg(translated_sentence, target_grammar)
            is_valid = bool(target_parse_tree)
            return translated_sentence, source_parse_tree, target_parse_tree, source_grammar, is_valid
        else:
            return None, source_parse_tree, None, source_grammar, False
    else:
        return None, None, None, source_grammar, False


def parse_with_cfg(sentence, grammar):
    parser = ChartParser(grammar)
    clean_sentence = sentence.lower().strip()
    if clean_sentence and clean_sentence[-1] in ['?', '!', '.'] and clean_sentence[-2] != ' ':
        clean_sentence = clean_sentence[:-1] + " " + clean_sentence[-1]

    tokens = word_tokenize(clean_sentence)
    tokens = [t for t in tokens if t.strip()]

    print(f"Attempting to parse: '{sentence}'")
    print(f"Tokens: {tokens}")
    print(f"Grammar start symbol: {grammar.start()}")

    if not tokens:
        return None

    try:
        trees = list(parser.parse(tokens))
        if trees:
            print(f"Successfully parsed: '{sentence}'")
            return trees[0]
        else:
            print(f"No parse tree found for: '{sentence}'")
            return None
    except ValueError as e:
        print(f"Parsing error (ValueError) for: '{sentence}' - {e}")
        return None
    except Exception as e:
        print(f"Unexpected parsing error for: {sentence} - {e}")
        return None

def translate_sentence(sentence, translation_dict):
    """
    Translates a sentence based on the provided translation dictionary.

    Args:
        sentence (str): The sentence to translate.
        translation_dict (dict): Translation dictionary.

    Returns:
        tuple: (translated_sentence, None, False) - target_parse_tree and is_valid are not determined here.
    """
    end_punct = ""
    original_sentence_for_translation = sentence.lower().strip()

    # Preserve punctuation at the end of the sentence
    if original_sentence_for_translation and original_sentence_for_translation[-1] in ['.', '!', '?']:
        end_punct = original_sentence_for_translation[-1]
        # Remove punctuation for tokenization if it's attached
        if len(original_sentence_for_translation) > 1 and original_sentence_for_translation[-2] != ' ':
            original_sentence_for_translation = original_sentence_for_translation[:-1].strip()


    tokens = word_tokenize(original_sentence_for_translation)
    tokens = [t for t in tokens if t.strip()] # Remove empty tokens after split
    translated_parts = []
    unknown_words = 0

    for token in tokens:
        if token in ['.', ',', '!', '?']: # Keep punctuation if it's a separate token
            translated_parts.append(token)
        elif token in translation_dict:
            translated_parts.append(translation_dict[token])
        else:
            translated_parts.append(token) # Keep original word if not in dictionary
            unknown_words +=1

    if unknown_words == len(tokens) and len(tokens) > 0 and not any(p in tokens for p in ['.', '!', '?']):
        return " ".join(tokens) + end_punct, None, False


    translated_sentence = " ".join(translated_parts)

    if end_punct and translated_sentence.strip() and not translated_sentence.endswith(tuple(punctuations.keys())):
        translated_sentence += " " + end_punct

    translated_sentence = translated_sentence.replace(" .", ".").replace(" ?", "?").replace(" !", "!").replace(" ,", ",")
    translated_sentence = " ".join(translated_sentence.split())

    return translated_sentence, None, False


def process_bulk_input(input_text, source_lang):
    """
    Processes a bulk input of sentences, parsing and translating each.

    Args:
        input_text (str): A string containing multiple sentences, one per line.
        source_lang (str): The source language ('english' or 'bugkalot').

    Returns:
        list: A list of tuples, where each tuple contains:
              (original_sentence, translated_sentence, source_parse_tree, target_parse_tree, grammar, is_valid_translation)
    """

    sentences = input_text.strip().split('\n')
    results = []

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        try:
            translated, source_tree, target_tree, grammar, valid_translation = parse_and_translate(sentence, source_lang)
            results.append((sentence, translated, source_tree, target_tree, grammar, valid_translation))
        except ValueError as e:
            results.append((sentence, None, None, None, None, False))

    return results

# main method
if __name__ == '__main__':
    try:
        nltk.data.find('tokenizers/punkt')
    except nltk.downloader.DownloadError:
        nltk.download('punkt')
    except Exception as e:
        nltk.download('punkt')

    #dataset
    input_text = """
    Opeyan togap
    Opeyan magu
    Opeyan maze
    Avan na bezaan ko
    Ngaden nema ngaden mo?
    Pegen taon kan man
    Entongoy abung zo
    Kumusta
    Katan-agem
    Salamat
    Penen egap keta mategedteged
    Paalam
    Obeza kabet ta emmbugkalot
    Ebegem owe
    Paki opom po oge
    Ampoy itognod mo
    Tognoden takappo
    Nagae pon ta pilak mo?
    Gamak koy to
    Kagagamakan ta ka
    Se ka ma opeza
    Kailangan koy madewep yo
    Pigey to
    Endengge kabet
    Agkipa a
    Begem poy ma pulet
    Annawed bet?
    Taggekot ka
    Kamo ka
    Awana gamak koy tan
    Natagew wak
    Aadaey en dapaten ko
    Napaa kak
    Awana gamak koy en owed abung
    Oto bet eman?
    Ottoy man
    Olikey ya legem
    Gamak mo bet
    Egkapa a
    Adugim ya
    Mad uwe
    Awan pa
    Annawed bet?
    Egepen taka no togap
    Pedeg ka!
    O ado itan
    O edep itan
    Peppeg mo
    Gamak gamak mi itan
    Opiyyala ka
    Obe-beya ka
    Wadetton emin ma gana-ganam
    En owede nu mateged teged
    Awana tama itan
    Naamoy itan
    Ikkegat mo
    Beyan mo bet iton logad
    Egapen si
    Gawen kopa
    Napampa-en kopa
    Awan pan inadok egapa
    Osadap ito!
    Man-taggat tak mad agdek
    Sibe-yek kak man
    Otakkip makedep ko
    Wadebet ma lugad non eketaam demi
    Mankapi kesi
    En oden nito magu
    O inilit nito magu
    En oden bet no mateged-teged?
    O ge-gemna nito togap
    Pegey ma pamasa'e?
    Gaano kategged ma tedak?
    En akag matedak nika to-togap
    Agkin en-opo-opo peppedek ki
    Wadebbet ta pakebegey yo?
    Engan kisi ngo
    Pegen emin?
    Gamak koy tan kilo mad iya
    Naitawtawak, itodom maben nawa
    Pede bet ta eppegen ko?
    Gamak kon tawegen ito
    Awana opeya mapenggem mok
    Ottakit ma eget ko
    Nauyegak, gamak kon enpedeg
    O a-aduy ma kinan mo
    Nagiyalat ka
    Owe ka ngo
    Kita kad man
    Kade-an mo?
    Eyap moy man
    Nay elag ka bet?
    Man peza ka
    Men se'e ka?
    On kewa ka?
    Me-idgew ma diyot
    Opezen ta-gang mo
    Masin man
    Nong-o kisi ngo
    Bangon ka ngo
    Enggoto ka ngo dek
    Saytoy me-a-tog no me wa'wa
    Ketak ke ngo
    Ekag ke ngo
    Kape gey e ekag zo
    Ngaden ne maodat man?
    """

    source_language = "bugkalot"  # or "english"

    results = process_bulk_input(input_text, source_language)

    print("\n--- Bulk Input Processing Results ---")
    valid_grammar_count = 0
    total_sentences = 0
    parsed_source_count = 0

    for original, translated, source_tree, target_tree, grammar, is_valid in results:
        total_sentences += 1
        print(f"\nOriginal ({source_language}): {original}")

        if source_tree:
            parsed_source_count += 1
            print(f"   Source Parse Tree FOUND for '{original}'")
        else:
            print(f"   SOURCE PARSE FAILED for '{original}' with {source_language} grammar.")

        if translated:
            print(f"   Translated: {translated}")
            if is_valid:
                valid_grammar_count += 1
                print(f"   Translated sentence ('{translated}') is VALID according to target grammar.")
                if not target_tree:
                    print(
                        f"      Target Parse Tree IS NONE for '{translated}', though is_valid was True (INVESTIGATE).")
            else:
                print(f"   Translated sentence ('{translated}') is INVALID according to target grammar.")
                if target_tree:
                    print(f"      Target Parse Tree FOUND for '{translated}' but deemed invalid (INVESTIGATE).")
                else:
                    print(
                        f"      Target Parse Tree IS NONE for '{translated}'. Translated sentence failed to parse with target grammar.")
        else:
            print("   Translation failed or was not possible (likely due to source parse failure).")

    print("\n--- Source Parsing Summary ---")
    print(f"Total sentences processed: {total_sentences}")
    print(
        f"Sentences whose ORIGINAL ({source_language}) form could be parsed: {parsed_source_count} ({(parsed_source_count / total_sentences) * 100 if total_sentences > 0 else 0:.2f}%)")