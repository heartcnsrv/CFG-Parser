import nltk
from nltk import CFG, word_tokenize, pos_tag
from nltk.parse import ChartParser, generate


"""
Program first tries to translate by exact phrase matching, kung wala, CFG na, BASED sa get_bugkalot_grammar at get_english_grammar.
If wala, POS tagged word by word translation na na hindi naman accurate grammar
If wala parin returns same word


COMMENT OUT AFTER MA DOWNLOAD FIRST TIME YUNG
       nltk.download('punkt')
       nltk.download('averaged_perceptron_tagger')
"""




# bugkalot structuring
def get_bugkalot_grammar():
    return CFG.fromstring("""
    S -> Question | Greeting | NP VP | VP NP | NP VP NP | Interjection S | S QuestionMarker
    NP -> Pronoun | Noun | Adj Noun | Det Noun | Pronoun Noun
    VP -> Verb | Verb NP | Adv VP | VP Adv | Verb Verb NP
    Question -> Pronoun Noun Pronoun Pronoun | Pronoun Verb Pronoun Pronoun QuestionMarker | WH VP | WH Aux NP | WH Aux Pronoun | WH Aux Pronoun VP | WH VP PUNCT | Aux NP VP PUNCT | Aux Pronoun VP PUNCT
    Pronoun -> "avan" | "ko" | "ngaden" | "mo" | "kan" | "zo" | "ka" | "egap" | "po" | "ta" | "maben" | "ito" | "awana" | "mok" | "ang" | "o" | "koy" | "seka" | "se" | "siyayde" | "sayde" | "sayto" | "sayman" | "man" | "kad" | "bet" | "ang" | "kon"
    Noun -> "togap" | "magu" | "maze" | "name" | "taon" | "abung" | "bugkalot" | "katan-agem" | "salamat" | "paalam" | "police" | "money" | "directions" | "tiyan" | "kinan" | "kumusta" | "sister/brother" | "food" | "abung" | "stomach" | "tedak"
    Verb -> "na" | "bezaan" | "entongoy" | "obeza" | "opo" | "ebegem" | "itanong" | "kayat" | "pede" | "tawegen" | "mapenggem" | "masakit" | "nauyegak" | "enpedeg" | "a-aduy" | "nagiyalat" | "owe" | "kita" | "naitawtawak" | "itodom" | "gamak" | "kailangan" | "nema" | "mategedteged" | "ebegem" | "opom" | "ampoy" | "itognod" | "tognoden" | "nagae" | "ta" | "gamak" | "kailangan" | "endengge" | "kenmita" | "agkipa" | "begem" | "annawed" | "taggekot" | "mangaden" | "kamo" | "natagew" | "aadaey" | "napaa" | "owed" | "oto" | "eman" | "olikey" | "egkapa" | "adugim" | "aden" | "awan" | "annawed" | "egepen" | "pedeg" | "itan" | "idap" | "peppeg" | "gama-gamak" | "wadetton" | "mateged" | "tama" | "naamoy" | "ikkegat" | "beyan" | "gamak" | "maki-opo" | "egapen" | "gawen" | "napampa-en" | "inadok" | "egapa" | "osadap" | "man-taggat" | "sibe-yek" | "otakkit" | "wadebet" | "eketaam" | "mankapi" | "oden" | "inilit" | "ge-gemna" | "pegey" | "teged" | "akag" | "agkin" | "en-opo-opo" | "peppedek" | "wadebbet" | "engan" | "pegen" | "tagewen" | "awana" | "opeya" | "mapenggem" | "ottakit" | "eget" | "nauyegak" | "kinan" | "owe" | "kita" | "kade-an" | "eyap" | "nay" | "aman" | "katakilitan" | "gawa-ganam" | "eppegen"
    Adj -> "opeyan" | "ma" | "opeya" | "opiyyala" | "obe-beya" | "emin" | "osadap" | "sibe-yek" | "mapia" | "nabayag" | "dakel" | "masakit" | "nagiyalat"
    Adv -> "kisi" | "pegen" | "owe" | "man" | "awan" | "keta" | "later" | "pay" | "laeng" | "met" | "bet" | "legem" | "nito" | "mad uwe" | "pa" | "egkapa" | "wadetton" | "mateged" | "ngo" | "kad"
    Prep -> "non" | "ma" | "di" | "nu"
    Det -> "a" | "poy"
    Greeting -> "opeyan" "togap" | "opeyan" "magu" | "opeyan" "maze" | "kumusta" | "salamat" | "paalam"
    Interjection -> "annawed"
    QuestionMarker -> "bet" | "?"
    PUNCT -> "." | "!" | "?" | ","
    """)

def get_english_grammar():
    return CFG.fromstring("""
    S -> NP VP | NP VP PUNCT | Greeting | Greeting PUNCT | NP | Question | Question PUNCT
    NP -> Adj Noun | Pronoun | Noun | Adj Pronoun | Pronoun Noun
    VP -> Verb | Verb NP | Verb Adj | Adv Verb | Verb Adv | Verb Pronoun | AuxNeg Verb
    Question -> WH VP | WH Aux NP | WH Aux Pronoun | WH Aux Pronoun VP | WH VP PUNCT | Aux NP VP PUNCT | Aux Pronoun VP PUNCT
    AuxNeg -> Aux "n't"

    # Pronouns
    Pronoun -> "i" | "you" | "your" | "it" | "me" | "this" | "that" | "what"

    # Determiners
    Det -> "a" | "the" | "this" | "that" | "these" | "those"

    # Nouns
    Noun -> "morning" | "afternoon" | "evening" | "name" | "year" | "vehicle" | "hello" | "sister/brother" | "food" | "where" | "stomach" | "directions"

    # Verbs
    Verb -> "want" | "need" | "know" | "speak" | "say" | "see" | "give" | "love" | "are" | "is" | "am" | "do" | "can" | "order" | "like" | "don't" | "live" | "check" | "hurts" | "eat" | "go" | "get up" | "feeling" | "buy" | "try" | "rest"

    # Adjectives
    Adj -> "good" | "beautiful" | "nice" | "old" | "new" | "happy" | "later" | "smart" | "all" | "delicious" | "married"

    # Adverbs
    Adv -> "again" | "now" | "very" | "really" | "how" | "just" | "already"

    # Greetings
    Greeting -> "hello" | "hi" | "goodbye" | "bye" | "thanks" | "thank" | "you"

    # Prepositions
    Prep -> "to" | "from" | "with" | "in" | "on" | "at" | "by"

    # WH-words
    WH -> "how" | "what" | "when" | "where" | "who" | "why"

    # Auxiliary verbs
    Aux -> "do" | "does" | "did" | "are" | "is" | "am" | "can" | "could" | "will" | "would"

    PUNCT -> "." | "!" | "?" | ","
    """)

# Dictionaries for Bugkalot - English translations
bugkalot_pronouns = {
    "ko": "i",
    "mo": "your",
    "kan": "you",
    "zo": "you",
    "ka": "you",
    "to": "it",
    "kopa": "me",
    "ito": "this",
    "ang": "my"
}

bugkalot_adjectives = {
    "opeyan": "good",
    "opeya": "beautiful",
    "opiyyala": "nice",
    "obe-beya": "smart",
    "emin": "all",
    "osadap": "delicious",
    "sibe-yek": "married",
    "masakit": "hurts"
}

bugkalot_nouns = {
    "togap": "morning",
    "magu": "afternoon",
    "maze": "evening",
    "kumusta": "hello",
    "ngaden": "name",
    "taon": "year",
    "tedak": "vehicle",
    "tiyan": "stomach",
    "abung": "where",
    "kinan": "food",
    "katan-agem": "sister/brother",
    "nawa": "directions"
}

bugkalot_verbs = {
    "na": "don't",
    "bezaan": "know",
    "entongoy": "live",
    "gamakan": "love",
    "gamak": "like",
    "gawen": "check",
    "otakkit": "hurts",
    "engan": "eat",
    "kita": "go",
    "bengon": "get up",
    "pede": "can",
    "tawegen": "buy",
    "eppegen": "try",
    "enpedeg": "rest"
}

bugkalot_adverbs = {
    "kisi": "again",
    "legem": "just",
    "man": "already",
    "pegen": "how"
}

bugkalot_prepositions = {
    "non": "in",
    "ma": "at"
}

punctuations = {
    ".": ".",
    "?": "?",
    "!": "!",
    ",": ","
}


english_pronouns = {v: k for k, v in bugkalot_pronouns.items()}
english_adjectives = {v: k for k, v in bugkalot_adjectives.items()}
english_nouns = {v: k for k, v in bugkalot_nouns.items()}
english_verbs = {v: k for k, v in bugkalot_verbs.items()}
english_adverbs = {v: k for k, v in bugkalot_adverbs.items()}
english_prepositions = {v: k for k, v in bugkalot_prepositions.items()}


bugkalot_word_dict = {**bugkalot_pronouns, **bugkalot_adjectives, **bugkalot_nouns,
                     **bugkalot_verbs, **bugkalot_adverbs, **bugkalot_prepositions, **punctuations}


english_word_dict = {**english_pronouns, **english_adjectives, **english_nouns,
                    **english_verbs, **english_adverbs, **english_prepositions}


pos_dict_mapping = {
   "PP": bugkalot_pronouns,  # Personal pronouns
   "JJ": bugkalot_adjectives,  # Adjectives
   "NN": bugkalot_nouns,  # Nouns
   "VB": bugkalot_verbs,  # Verbs
   "RB": bugkalot_adverbs,  # Adverbs
   "IN": bugkalot_prepositions,  # Prepositions
}
def parse_with_cfg(sentence, grammar):
   # print("\n parsing with CFG: {sentence}")
   parser = ChartParser(grammar)
   clean_sentence = sentence.lower().strip()
   for punct in ['.', ',', '!', '?']:
       if clean_sentence.endswith(punct):
           clean_sentence = clean_sentence[:-1] + " " + punct


   tokens = word_tokenize(clean_sentence)
   print(f"Tokens: {tokens}")


   tokens = [t for t in tokens if t.strip()]


   try:
       trees = list(parser.parse(tokens))
       if trees:
           # print(f" Successful")
           return trees[0]
       else:
           print("No parse tree found with this grammar")
           return None
   except Exception as e:
       print(f"Parsing error: {e}")
       return None




def get_syntactic_structure(parse_tree):
   if parse_tree:
       structure = []
       for subtree in parse_tree.subtrees():
           if subtree.label() in ['S', 'NP', 'VP', 'PP', 'Greeting', 'Question']:
               structure.append(f"{subtree.label()}: {' '.join(subtree.leaves())}")
       return structure
   return []




def validate_grammar(sentence, grammar):
   """Check if the sentence is valid according to the given grammar"""
   parser = RecursiveDescentParser(grammar)
   tokens = word_tokenize(sentence.lower())
   tokens = [t for t in tokens if t.strip()]


   try:
       trees = list(parser.parse(tokens))
       return len(trees) > 0
   except Exception as e:
       print(f"Validation error: {e}")
       return False




def extract_roles(parse_tree):
   roles = {"NP": [], "VP": [], "PUNCT": []}
   for subtree in parse_tree.subtrees():
       label = subtree.label()
       if label in roles:
           roles[label].append(" ".join(subtree.leaves()))
   return roles


def reorder_to_bugkalot_structure(roles):
   # For now assume S -> NP VP
   np = roles.get("NP", [""])[0]
   vp = roles.get("VP", [""])[0]
   punct = roles.get("PUNCT", [""])[0] if roles.get("PUNCT") else ""
   return f"{np} {vp} {punct}".strip()


def translate_sentence(sentence, source_dict, target_grammar):
    end_punct = ""
    if sentence and sentence[-1] in ['.', '!', '?']:
        end_punct = sentence[-1]
        sentence = sentence[:-1]

    tokens = word_tokenize(sentence.lower())
    tokens = [t for t in tokens if t.strip()]
    translated_parts = []

    for token in tokens:
        if token in ['.', ',', '!', '?']:
            translated_parts.append(token)
        elif token in source_dict:
            translated_parts.append(source_dict[token])
        else:
            translated_parts.append(token)  # Keep original word

    translated_sentence = " ".join(translated_parts)
    if end_punct and not translated_sentence.endswith(tuple(['.', '!', '?'])):
        translated_sentence += end_punct

    parse_tree = parse_with_cfg(translated_sentence, target_grammar)
    is_valid = bool(parse_tree)

    return translated_sentence, parse_tree, is_valid

def translate_with_cfg(sentence, source_lang):
    if source_lang.lower() == "english":
        grammar = get_english_grammar()
        parse_tree = parse_with_cfg(sentence, grammar)
        if parse_tree:
            translated_sentence, target_parse_tree, is_valid = translate_sentence(
                sentence, english_word_dict, get_bugkalot_grammar()
            )
            return f"[cfg] {translated_sentence}", target_parse_tree, get_bugkalot_grammar(), is_valid
    elif source_lang.lower() == "bugkalot":
        grammar = get_bugkalot_grammar()
        parse_tree = parse_with_cfg(sentence, grammar)
        if parse_tree:
            translated_sentence, target_parse_tree, is_valid = translate_sentence(
                sentence, bugkalot_word_dict, get_english_grammar()
            )
            return f"Translated sentence: {translated_sentence}", target_parse_tree, get_english_grammar(), is_valid
    return None, None, None, False


def main():
   # nltk.download()
   try:
       # DL IF HINDI PA !!
       # nltk.download('punkt')
       # nltk.download('averaged_perceptron_tagger')


       # print_dictionary_mappings() #Debug print everything


       while True:
           print("\n===== Bugkalot Translator =====")
           print("\nChoose an option to start:")
           print("1. Translate from English to Bugkalot")
           print("2. Translate from Bugkalot to English")
           print("3. Exit")


           choice = input("\nEnter your choice (1-3): ").strip()


           if choice == "1":
               source_lang = "english"
               target_lang = "bugkalot"
               prompt = "Enter an English sentence: "
           elif choice == "2":
               source_lang = "bugkalot"
               target_lang = "english"
               prompt = "Enter a Bugkalot sentence: "
           elif choice == "3":
               print("\nThank you for using the Bugkalot Translator!")
               break
           else:
               print("Invalid choice. Please choose 1, 2, OR 3")
               continue


           sentence = input(prompt).strip()
           if not sentence:
               print("No sentence entered.")
               continue


           translation_result, target_parse_tree, target_grammar, is_valid = translate_with_cfg(sentence, source_lang)


           if translation_result:
               print(f"\nTranslation Result: {translation_result}")


               if is_valid:
                   print(f"\nThe translation IS VALID according to {target_lang.capitalize()} grammar.")
               else:
                   print(f"\nThe translation is NOT VALID according to {target_lang.capitalize()} grammar.")


               if target_parse_tree:
                   print(f"\nParsing with {target_lang.capitalize()} grammar (target language):")


                   print("\nTarget Language Syntactic Structure:")
                   structure = get_syntactic_structure(target_parse_tree)
                   for part in structure:
                       print(f"- {part}")


                   print("\nTarget Language Parse Tree:")
                   print(target_parse_tree)
               else:
                   print(f"\nCould not generate a parse tree for the translation.")
           else:
               print("\nCould not translate the sentence using CFG.")


           print("\n=== translation complete ===")




   except KeyboardInterrupt:
       print("\nExiting...")
       return




if __name__ == "__main__":
   main()
