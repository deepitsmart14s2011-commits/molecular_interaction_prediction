
# tests/test_prediction.py

import math

import pytest

from src.predict import (
    encode_drug,
    encode_protein,
    predict_binding_affinity,
    drug_vocab,
    protein_vocab,
    MAX_DRUG_LENGTH,
    MAX_PROTEIN_LENGTH,
    PAD_ID,
    UNK_ID
)


# --------------------------------------------------
# TEST 1: DRUG ENCODING
# --------------------------------------------------

def test_drug_encoding_returns_correct_length():

    result = encode_drug("CCO")

    assert len(result) == MAX_DRUG_LENGTH


def test_drug_encoding_returns_integer_ids():

    result = encode_drug("CCO")

    assert all(isinstance(value, int) for value in result)


def test_drug_encoding_uses_padding():

    result = encode_drug("CCO")

    expected = [
        drug_vocab.get(character, UNK_ID)
        for character in "CCO"
    ]

    assert result[:3] == expected

    assert all(
        value == PAD_ID
        for value in result[3:]
    )


def test_drug_encoding_rejects_empty_input():

    with pytest.raises(ValueError):
        encode_drug("")


# --------------------------------------------------
# TEST 2: PROTEIN ENCODING
# --------------------------------------------------

def test_protein_encoding_returns_correct_length():

    result = encode_protein("MKWVTFIS")

    assert len(result) == MAX_PROTEIN_LENGTH


def test_protein_encoding_returns_integer_ids():

    result = encode_protein("MKWVTFIS")

    assert all(isinstance(value, int) for value in result)


def test_protein_encoding_is_case_insensitive():

    upper = encode_protein("MKWVTFIS")

    lower = encode_protein("mkwvtfis")

    assert upper == lower


def test_protein_encoding_removes_whitespace():

    normal = encode_protein("MKWVTFIS")

    spaced = encode_protein("MKWV TFIS")

    assert normal == spaced


def test_protein_encoding_rejects_empty_input():

    with pytest.raises(ValueError):
        encode_protein("")


# --------------------------------------------------
# TEST 3: SEQUENCE TRUNCATION
# --------------------------------------------------

def test_drug_sequence_truncation():

    long_smiles = "C" * (MAX_DRUG_LENGTH + 20)

    result = encode_drug(long_smiles)

    assert len(result) == MAX_DRUG_LENGTH


def test_protein_sequence_truncation():

    long_protein = "A" * (MAX_PROTEIN_LENGTH + 100)

    result = encode_protein(long_protein)

    assert len(result) == MAX_PROTEIN_LENGTH


# --------------------------------------------------
# TEST 4: VOCABULARY VALIDATION
# --------------------------------------------------

def test_vocabulary_is_not_empty():

    assert len(drug_vocab) > 0

    assert len(protein_vocab) > 0


def test_padding_and_unknown_ids_are_defined():

    assert isinstance(PAD_ID, int)

    assert isinstance(UNK_ID, int)

    assert PAD_ID != UNK_ID


# --------------------------------------------------
# TEST 5: MODEL PREDICTION
# --------------------------------------------------

def test_prediction_returns_float():

    result = predict_binding_affinity(
        "CCO",
        "MKWVTFISLLFLFSSAYS"
    )

    assert isinstance(result, float)


def test_prediction_is_finite():

    result = predict_binding_affinity(
        "CCO",
        "MKWVTFISLLFLFSSAYS"
    )

    assert math.isfinite(result)


def test_prediction_rejects_empty_drug():

    with pytest.raises(ValueError):

        predict_binding_affinity(
            "",
            "MKWVTFISLLFLFSSAYS"
        )


def test_prediction_rejects_empty_protein():

    with pytest.raises(ValueError):

        predict_binding_affinity(
            "CCO",
            ""
        )
