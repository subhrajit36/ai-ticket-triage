from triage.preprocess import clean_text, preprocess_ticket


def test_whitespace_collapsed_and_trimmed():
    assert clean_text("  hello \n\n  world\t ") == "hello world"


def test_repeated_punctuation_collapsed():
    assert clean_text("Help!!!! why??? ok,, fine......") == "Help! why? ok, fine..."


def test_casing_preserved():
    assert clean_text("URGENT please") == "URGENT please"


def test_idempotent():
    s = "  Wait!!?!  what...... is \n this??  "
    assert clean_text(clean_text(s)) == clean_text(s)


def test_preprocess_record_counts():
    rec = preprocess_ticket({"ticket_id": "X", "customer_message": "  Can't   log in!!! "})
    assert rec == {"ticket_id": "X", "original_text": "  Can't   log in!!! ", "cleaned_text": "Can't log in!",
                   "char_count": 13, "word_count": 3}
