import nltk
from nltk import CFG, word_tokenize, pos_tag
from nltk.parse import RecursiveDescentParser
from nltk.parse.generate import generate

"""
Program first tries to translate by exact phrase matching, kung wala, CFG na, BASED sa get_bugkalot_grammar at get_english_grammar. 
If wala, POS tagged word by word translation na na hindi naman accurate grammar
If wala parin returns same word

COMMENT OUT AFTER MA DOWNLOAD FIRST TIME YUNG
        nltk.download('punkt')
        nltk.download('averaged_perceptron_tagger')


"""

"""
REMOVE PUNCT : too restrictive
"""


def get_bugkalot_grammar():
    return CFG.fromstring("""
    S -> NP VP | NP VP PUNCT | Greeting | Greeting PUNCT | NP | Question | Question PUNCT
    NP -> Pronoun | Pronoun Noun | Pronoun Verb Prep Verb | Adj Noun 
    VP -> Verb | Verb NP | Adv Verb | Verb Adv

    # Bugkalot (individual words)
    Pronoun -> "seka" | "se" | "ak" | "ko" | "siyayde" | "sayde" | "sayto" | "sayman"
    Adj -> "opezan" | "inilit" | "gamak-gamak" | "gamak" | "opeza"
    Noun -> "togap" | "magu" | "maze" | "pamasa-e" | "kilo" | "matedak" | "to-togap" | "pakebegey" | "tedak" | "kumusta"
    Verb -> "bezaan" | "gamak" | "avaan" | "naitawtawak" | "itodom" | "pede" | "gamak-gamak" | "pabegat" | "binegat"
    Prep -> "non" | "ma"  
    Adv -> "kisi"  
    Det -> "a" | "the"
    PUNCT -> "." | "!" | "?" | ","
    """)


def get_english_grammar():
    return CFG.fromstring("""
    S -> NP VP | NP VP PUNCT | Greeting | Greeting PUNCT | NP | Question | Question PUNCT
    NP -> Pronoun Noun | Pronoun Noun PUNCT | Pronoun Verb Prep Verb | Adj Noun
    VP -> Verb | Verb NP | Verb Adj | Adv Verb | Verb Adv | Verb Pronoun
    Question -> WH VP | WH Aux NP | WH Aux Pronoun | WH Aux Pronoun VP

    Pronoun -> "i" | "you" | "he" | "she" | "it" | "we" | "they" | "my" | "your" | "me"
    Det -> "a" | "the" | "this" | "that" | "these" | "those"
    Noun -> "morning" | "afternoon" | "evening" | "name" | "help" | "day" | "night" | "hello" | "goodbye" | "money"
    Verb -> "want" | "need" | "know" | "speak" | "say" | "see" | "give" | "love" | "are" | "is" | "am" | "do" | "can" | "order"
    Adj -> "good" | "beautiful" | "nice" | "old" | "new" | "happy" | "later"
    Adv -> "again" | "now" | "later" | "very" | "really"
    Greeting -> "hello" | "hi" | "goodbye" | "bye" | "thanks" | "thank" | "you"
    Prep -> "to" | "from" | "with" | "in" | "on" | "at" | "by"
    WH -> "how" | "what" | "when" | "where" | "who" | "why"
    Aux -> "are" | "is" | "am" | "do" | "does" | "did" | "can" | "could" | "will" | "would"
    PUNCT -> "." | "!" | "?" | ","
    """)


# Dictionaries for Bugkalot - English translations
bugkalot_pronouns = {
    "ko": "i",
    "mo": "your",
}

bugkalot_adjectives = {
    "opezan": "good",
    "opeza": "beautiful",
}

bugkalot_nouns = {
    "togap": "morning",
    "magu": "afternoon",
    "maze": "evening",
    "kumusta": "hello",
    "pakebegey": "help",
    "tedak": "name"
}

bugkalot_verbs = {
    "bezaan": "know",
    "avan": "don't",
    "avaan": "don't",
    "gamak": "want",
    "pede": "can",
    "naitawtawak": "speak"
}

bugkalot_adverbs = {
    "kisi": "again"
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

# Phrase dictionaries
bugkalot_to_english = {  # not everything i removed some
    "opezan togap": "good morning",
    "opezan magu": "good afternoon",
    "opezan maze": "good evening",
    "avan na bezaan ko": "i don't know",
    "ampoy nema ngaden mo?": "what is your name?",
    "pegen taon kan man?": "how old are you?",
    "entongoy abung zo?": "where do you live?",
    "kumusta": "hello"
}

english_to_bugkalot = {}
for bugkalot_phrase, english_phrase in bugkalot_to_english.items():
    english_cleaned = english_phrase.lower().rstrip('.,!?')
    english_to_bugkalot[english_cleaned] = bugkalot_phrase


def get_translation(word, word_dict):
    """
    Helper function that returns translated word if available in dictionary.
    Otherwise, it returns the word itself.

    Args:
    - word (str): The word to be translated.
    - word_dict (dict): The dictionary to use for translation.

    Returns:
    - str: The translated word or the original word.
    """
    return word_dict.get(word.lower(), word)


def translate_by_phrase(sentence, source_lang):
    print(f"\nPhrase translation: {sentence}")
    end_punct = ""
    if sentence and sentence[-1] in ['.', '!', '?']:
        end_punct = sentence[-1]

        stripped_sentence = sentence.strip().rstrip('.!?').lower()
        print(f"Stipped sentence: '{stripped_sentence}'")

        # Select correct dictionary based on source language
        phrase_dict = bugkalot_to_english if source_lang.lower() == "bugkalot" else english_to_bugkalot

        # Try exact phrase match
        if stripped_sentence in phrase_dict:
            translation = phrase_dict[stripped_sentence]
            if end_punct and not translation.rstrip('.!?') + end_punct:
                translation = translation.rstrip('.!?') + end_punct
            print(f"PHRASE MATCHED: '{stripped_sentence}' -> '{translation}'")
            return translation

        print(f"No phrase match found")
        return None


def translate_with_cfg(sentence, source_lang):
    print(f"\nStarting CFG translation")

    # Phrase translation
    phrase_translation = translate_by_phrase(sentence, source_lang)
    if phrase_translation:
        return f"[phrase] {phrase_translation}"

    end_punct = ""
    if sentence and sentence[-1] in ['.', '!', '?']:
        end_punct = sentence[-1]
        sentence = sentence[:-1]  # remove for parsing

    # Set grammar based on source language
    grammar = get_english_grammar() if source_lang.lower == "english" else get_bugkalot_grammar()

    # Parse sentence with chosen grammar
    parse_tree = parse_with_cfg(sentence, grammar)
    if parse_tree:
        print("\nParsing with CFG grammar")
        print(parse_tree)

        translation_parts = []
        words = parse_tree.leaves()

        # Word-by-word translation based on POS
        for word in words:
            if word in ['.', ',', '!', '?']:
                translation_parts.append(word)
                continue

            # Use the helper function for translation
            translated_word = get_translation(word,
                                              english_word_dict if source_lang.lower() == "english" else bugkalot_word_dict)
            translation_parts.append(translated_word)
            print(f"'{word}' -> '{translated_word}'")

        # Combine translated parts and add punctuation back
        result = " ".join(translation_parts).strip()
        if end_punct and not result.endswith(tuple(['.', '!', '?'])):
            result += end_punct
            print(f"Add punctuation back: '{result}'")

        return f"[cfg] {result}"

    # If CFG translation fails, fallback to word-by-word translation
    return translate_by_word(sentence + end_punct, source_lang)


def translate_by_word(sentence, source_lang):
    print(f"\nStarting word-by-word translation")
    end_punct = ""
    if sentence and sentence[-1] in ['.', '!', '?']:
        end_punct = sentence[-1]
        sentence = sentence[:-1]  # Remove punctuation

    # Tokenize sentence
    words = word_tokenize(sentence.lower())
    print(f"Tokenized words: {words}")
    translation = []

    # Selects appropriate word dictionary
    word_dict = english_word_dict if source_lang.lower() == "english" else bugkalot_word_dict

    # Word translation
    for word in words:
        if word in ['.', ',', '!', '?']:  # directly add punctuation to translation
            translation.append(word)
            continue

        translated_word = get_translation(word, word_dict)  # use helper function
        translation.append(translated_word)
        print(f"'{word}' -> '{translated_word}'")

    # Rebuilds sentence
    result = " ".join(translation).strip()
    if end_punct:
        result = result.rstrip('.!?') + end_punct
        print(f"add punctuation back: '{result}'")

    return f"[wbw] {result}"


def print_dictionary_mappings(): # PRINT EVERYTHING
    print("\nBUGKALOT TO ENGLISH")
    print("PRONOUNS:")
    for bugkalot, english in bugkalot_pronouns.items():
        print(f"  {bugkalot} -> {english}")

    print("\nADJECTIVES:")
    for bugkalot, english in bugkalot_adjectives.items():
        print(f"  {bugkalot} -> {english}")

    print("\nNOUNS:")
    for bugkalot, english in bugkalot_nouns.items():
        print(f"  {bugkalot} -> {english}")

    print("\nVERBS:")
    for bugkalot, english in bugkalot_verbs.items():
        print(f"  {bugkalot} -> {english}")

    print("\nENG > BUGKALOT PHRASES")
    for english, bugkalot in english_to_bugkalot.items():
        print(f"  {english} -> {bugkalot}")


def parse_with_cfg(sentence, grammar):
    print(f"\n parsing with CFG: {sentence}")
    parser = RecursiveDescentParser(grammar)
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
            print(f" Successful")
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


def translate_by_phrase(sentence, source_lang):
    print(f"\n phrase translation: {sentence}")
    end_punct = ""
    if sentence and sentence[-1] in ['.', '!', '?']:
        end_punct = sentence[-1]

    stripped_sentence = sentence.strip().rstrip('.!?').lower()
    print(f"stripped sentence: '{stripped_sentence}'")

    # Add punctuation to translation
    if source_lang.lower() == "bugkalot":
        if stripped_sentence in bugkalot_to_english:
            translation = bugkalot_to_english[stripped_sentence]
            if end_punct and not translation.endswith(tuple(['.', '!', '?'])):
                translation = translation.rstrip('.!?') + end_punct
            print(f"PHRASE MATCHED: '{stripped_sentence}' -> '{translation}'")
            return translation
        print(f"No phrase match found in bugkalot_to_english")
    elif source_lang.lower() == "english":
        if stripped_sentence in english_to_bugkalot:
            translation = english_to_bugkalot[stripped_sentence]
            if end_punct and not translation.endswith(tuple(['.', '!', '?'])):
                translation = translation.rstrip('.!?') + end_punct
            print(f"PHRASE MATCHED: '{stripped_sentence}' -> '{translation}'")
            return translation
        print(f"No phrase match found in english_to_bugkalot")

    print("Phrase translation failed, CFG next")
    return None


def translate_with_cfg(sentence, source_lang):
    print(f"\n Starting CFG translation ")

    # phrase translation first
    phrase_translation = translate_by_phrase(sentence, source_lang)
    if phrase_translation:
        return f"[phrase] {phrase_translation}"

    end_punct = ""
    if sentence and sentence[-1] in ['.', '!', '?']:
        end_punct = sentence[-1]
        sentence = sentence[:-1]  # Remove for parsing
        print(f"Removed punctuation for parsing: '{sentence}', punct: '{end_punct}'")

    if source_lang.lower() == "english":
        grammar = get_english_grammar()
        print("Using English grammar for parsing")
        parse_tree = parse_with_cfg(sentence, grammar)

        if parse_tree:
            print("\nparsed with English grammar")
            print(parse_tree)

            translation_parts = []
            print("\nWord-by-word translation in CFG:")
            words = parse_tree.leaves()
            for word in words:
                word_lower = word.lower()
                if word_lower in ['.', ',', '!', '?']:
                    translation_parts.append(word_lower)
                    print(f"'{word_lower}' -> '{word_lower}' (punctuation)")
                    continue
                if word_lower in english_word_dict:
                    bugkalot_word = english_word_dict[word_lower]
                    translation_parts.append(bugkalot_word)
                    print(f"'{word_lower}' -> '{bugkalot_word}' (from dict)")
                else:
                    # If no translation keep original word
                    translation_parts.append(word_lower)
                    print(f"'{word_lower}' -> '{word_lower}' (unchanged - no translation)")

            result = " ".join(translation_parts)
            if end_punct and not result.endswith(tuple(['.', '!', '?'])):
                result = result + end_punct
                print(f" Add punctuation back: '{result}'")

            return f"[cfg] {result}"

    elif source_lang.lower() == "bugkalot":
        grammar = get_bugkalot_grammar()
        print("Using Bugkalot grammar for parsing")
        parse_tree = parse_with_cfg(sentence, grammar)

        if parse_tree:
            print("\nSuccessfully parsed with Bugkalot grammar")
            print(parse_tree)

            translation_parts = []
            print("\nWord-by-word translation in CFG:")

            words = parse_tree.leaves()

            for word in words:
                word_lower = word.lower()
                if word_lower in ['.', ',', '!', '?']:
                    translation_parts.append(word_lower)
                    print(f"'{word_lower}' -> '{word_lower}' (punctuation)")
                    continue

                if word_lower in bugkalot_word_dict:
                    english_word = bugkalot_word_dict[word_lower]
                    translation_parts.append(english_word)
                    print(f"'{word_lower}' -> '{english_word}' (from dict)")
                else:
                    translation_parts.append(word_lower)
                    print(f"'{word_lower}' -> '{word_lower}' (unchanged - no translation)")

            result = " ".join(translation_parts)

            if end_punct and not result.endswith(tuple(['.', '!', '?'])):
                result = result + end_punct
                print(f"Add punctuation back: '{result}'")

            return f"[cfg] {result}"

    print("CFG translation failed, falling back to word-by-word")
    # If CFG parsing fails do word-by-word translation
    return translate_by_word(sentence + end_punct, source_lang)


def translate_by_word(sentence, source_lang):
    print(f"\nStarting word-by-word translation")
    end_punct = ""
    if sentence and sentence[-1] in ['.', '!', '?']:
        end_punct = sentence[-1]
        sentence = sentence[:-1]
        print(f"Removed punctuation for word-by-word: '{sentence}', punct: '{end_punct}'")

    # tokenize
    words = word_tokenize(sentence.lower())
    print(f"Tokenized words: {words}")
    translation = []

    if source_lang.lower() == "english":
        tagged_words = pos_tag(words)
        print(f"POS Tagged words: {tagged_words}")

        for word, tag in tagged_words:
            word_lower = word.lower()

            if word_lower in ['.', ',', '!', '?']:
                translation.append(word_lower)
                print(f"'{word_lower}' -> '{word_lower}' (punctuation)")
                continue

            # Direct word match
            if word_lower in english_word_dict:
                bugkalot_word = english_word_dict[word_lower]
                translation.append(bugkalot_word)
                print(f"'{word_lower}' -> '{bugkalot_word}' (direct word match)")
                continue

            # Try match by POS tag
            pos_category = tag[:2]  # First two chars of POS tag
            if pos_category in pos_dict_mapping:
                pos_dict = pos_dict_mapping[pos_category]

                found = False
                for bug, eng in pos_dict.items():
                    if eng.lower() == word_lower:
                        translation.append(bug)
                        print(f"'{word_lower}' -> '{bug}' (POS match: {tag})")
                        found = True
                        break

                if not found:
                    # Keep original if no translation found
                    translation.append(word)
                    print(f"'{word_lower}' -> '{word}' (unchanged - no POS match)")
            else:
                translation.append(word)
                print(f"{word_lower}' -> '{word}' (unchanged - no POS category)")

    else:  # Bugkalot to English
        for word in words:
            word_lower = word.lower()

            if word_lower in ['.', ',', '!', '?']:
                translation.append(word_lower)
                print(f"'{word_lower}' -> '{word_lower}' (punctuation)")
                continue

            if word_lower in bugkalot_word_dict:
                english_word = bugkalot_word_dict[word_lower]
                translation.append(english_word)
                print(f"'{word_lower}' -> '{english_word}' (from dict)")
            else:
                translation.append(word)
                print(f"'{word_lower}' -> '{word}' (unchanged - no translation)")

    result = " ".join(translation)
    result = " ".join([w for w in result.split() if w])
    for punct in ['.', ',', '!', '?']:
        result = result.replace(f" {punct}", punct)

    # add back end punctuation
    if end_punct:
        result = result.rstrip('.!?') + end_punct
        print(f"add punctuation back: '{result}'")

    return f"[wbw] {result}"


def print_dictionary_mappings():  # PRINT EVERYTHING
    print("\nBUGKALOT TO ENGLISH")
    print("PRONOUNS:")
    for bugkalot, english in bugkalot_pronouns.items():
        print(f"  {bugkalot} -> {english}")

    print("\nADJECTIVES:")
    for bugkalot, english in bugkalot_adjectives.items():
        print(f"  {bugkalot} -> {english}")

    print("\nNOUNS:")
    for bugkalot, english in bugkalot_nouns.items():
        print(f"  {bugkalot} -> {english}")

    print("\nVERBS:")
    for bugkalot, english in bugkalot_verbs.items():
        print(f"  {bugkalot} -> {english}")

    print("\nENG > BUGKALOT PHRASES")
    for english, bugkalot in english_to_bugkalot.items():
        print(f"  {english} -> {bugkalot}")


def main():
    #nltk.download()
    try:
        #DL IF HINDI PA !!
        #nltk.download('punkt')
        #nltk.download('averaged_perceptron_tagger')

        print_dictionary_mappings() #Debug print everything

        while True:
            print("\n===== Bugkalot Translator =====")
            print("\nChoose an option to start:")
            print("1. Translate from English to Bugkalot")
            print("2. Translate from Bugkalot to English")
            print("3. Exit")

            choice = input("\nEnter your choice (1-3): ").strip()

            if choice == "1":
                source_lang = "english"
                prompt = "Enter an English sentence: "
            elif choice == "2":
                source_lang = "bugkalot"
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

            print("\n=== translation")

            # Try phrase translation first
            phrase_translation = translate_by_phrase(sentence, source_lang)
            if phrase_translation:
                print("\nPhrase Translation Result:")
                print(f"[PHRASE_MATCH] {phrase_translation}")
                continue  # If exact phrase match, no need for other methods, ends early

            # Then try CFG translation
            cfg_translation = translate_with_cfg(sentence, source_lang)
            if cfg_translation:
                if cfg_translation.startswith("[CFG TRANSLATED]"):
                    print("\nCFG Translation:")
                    print(cfg_translation)
                else:
                    print("\nWord-by-Word Translation (CFG):")
                    print(cfg_translation)

            if source_lang == "english":
                grammar = get_english_grammar()
                lang = "English"
            else:
                grammar = get_bugkalot_grammar()
                lang = "Bugkalot"

            print(f"\nParsing with {lang} grammar:")
            parse_tree = parse_with_cfg(sentence, grammar)
            if parse_tree:
                print("\nSyntactic Structure:")
                structure = get_syntactic_structure(parse_tree)
                for part in structure:
                    print(f"- {part}")

                print("\nParse Tree:")
                print(parse_tree)
            else:
                print(f"\nCFG - Could not parse the sentence with {lang} grammar.")
                clean_sentence = sentence.lower()
                tokens = word_tokenize(clean_sentence)
                print("Tokens:", tokens)

    except KeyboardInterrupt:
        print("\nExiting...")
        return


if __name__ == "__main__":
    main()