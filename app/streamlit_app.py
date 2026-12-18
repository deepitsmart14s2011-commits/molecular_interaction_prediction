
# app/streamlit_app.py

import sys
from pathlib import Path

import streamlit as st


# --------------------------------------------------
# 1. PROJECT PATH
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


# --------------------------------------------------
# 2. IMPORT PREDICTION FUNCTION
# --------------------------------------------------

from src.predict import (
    predict_binding_affinity,
    MAX_DRUG_LENGTH,
    MAX_PROTEIN_LENGTH
)


# --------------------------------------------------
# 3. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Molecular Interaction Predictor",
    page_icon="🧬",
    layout="wide"
)


# --------------------------------------------------
# 4. APPLICATION HEADER
# --------------------------------------------------

st.title("🧬 Molecular Interaction Predictor")

st.subheader(
    "Drug–Target Binding Affinity Prediction Using Deep Learning"
)

st.write(
    """
    This application uses a trained two-branch CNN model
    to estimate drug–target binding affinity from a drug
    SMILES representation and a protein amino acid sequence.
    """
)

st.divider()


# --------------------------------------------------
# 5. PROJECT INFORMATION
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Model",
        value="Two-Branch CNN"
    )

with col2:
    st.metric(
        label="Dataset",
        value="DAVIS"
    )

with col3:
    st.metric(
        label="Prediction",
        value="pKd"
    )


st.divider()


# --------------------------------------------------
# 6. USER INPUT SECTION
# --------------------------------------------------

st.header("Enter Molecular Information")

st.info(
    "Enter a drug SMILES string and a protein amino acid "
    "sequence to generate a binding affinity prediction."
)

with st.form("prediction_form"):

    drug_smiles = st.text_input(
        "Drug SMILES",
        placeholder="Example: CCO",
        help="Enter the drug's SMILES representation."
    )

    protein_sequence = st.text_area(
        "Protein Amino Acid Sequence",
        placeholder="Example: MKWVTFISLLFLFSSAYS",
        height=150,
        help="Enter the target protein sequence using amino acid letters."
    )

    submitted = st.form_submit_button(
        "Predict Binding Affinity",
        use_container_width=True
    )


# --------------------------------------------------
# 7. PREDICTION SECTION
# --------------------------------------------------

if submitted:

    drug_smiles = drug_smiles.strip()

    protein_sequence = "".join(
        protein_sequence.upper().split()
    )

    # Validate empty inputs
    if not drug_smiles:
        st.error("Please enter a Drug SMILES string.")

    elif not protein_sequence:
        st.error("Please enter a protein sequence.")

    else:

        # Validate protein characters using the
        # alphabet accepted by project preprocessing.
        allowed_amino_acids = set(
            "ACDEFGHIKLMNPQRSTVWYBXZJUO"
        )

        invalid_characters = sorted(
            set(protein_sequence) - allowed_amino_acids
        )

        if invalid_characters:

            st.error(
                "Invalid protein sequence characters: "
                + ", ".join(invalid_characters)
            )

        else:

            try:

                with st.spinner(
                    "Analyzing molecular sequences..."
                ):

                    predicted_pkd = predict_binding_affinity(
                        drug_smiles,
                        protein_sequence
                    )

                # ----------------------------------
                # DISPLAY RESULT
                # ----------------------------------

                st.divider()

                st.header("Prediction Result")

                result_col1, result_col2 = st.columns(2)

                with result_col1:

                    st.metric(
                        label="Predicted Binding Affinity",
                        value=f"{predicted_pkd:.4f} pKd"
                    )

                with result_col2:

                    st.metric(
                        label="Drug Sequence Length",
                        value=len(drug_smiles)
                    )

                st.success(
                    "Prediction generated successfully!"
                )

                # ----------------------------------
                # INPUT SUMMARY
                # ----------------------------------

                with st.expander("View Input Summary"):

                    st.write("**Drug SMILES:**")
                    st.code(drug_smiles)

                    st.write("**Protein Sequence:**")
                    st.code(protein_sequence)

                    st.write(
                        f"Original drug length: {len(drug_smiles)}"
                    )

                    st.write(
                        f"Original protein length: {len(protein_sequence)}"
                    )

                    if len(drug_smiles) > MAX_DRUG_LENGTH:
                        st.warning(
                            "Drug sequence was truncated to the "
                            "maximum training length."
                        )

                    if len(protein_sequence) > MAX_PROTEIN_LENGTH:
                        st.warning(
                            "Protein sequence was truncated to the "
                            "maximum training length."
                        )

                # ----------------------------------
                # SCIENTIFIC INTERPRETATION
                # ----------------------------------

                st.subheader("Understanding the Result")

                st.write(
                    """
                    The predicted pKd is a computational estimate
                    produced by the trained model.

                    A higher pKd generally indicates stronger
                    predicted binding affinity, assuming comparable
                    assay conditions.
                    """
                )

                st.warning(
                    """
                    Research limitation: This prediction is not
                    experimental confirmation of molecular binding.
                    It does not establish drug safety, efficacy,
                    or clinical suitability. The model was trained
                    using the DAVIS kinase-focused dataset.
                    """
                )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )


# --------------------------------------------------
# 8. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("🧬 Project Details")

    st.write("**Project:**")
    st.write("Molecular Interaction Prediction")

    st.write("**Deep Learning Model:**")
    st.write("Two-Branch CNN")

    st.write("**Dataset:**")
    st.write("DAVIS")

    st.write("**Input 1:**")
    st.write("Drug SMILES")

    st.write("**Input 2:**")
    st.write("Protein Sequence")

    st.write("**Output:**")
    st.write("Predicted pKd")

    st.divider()

    st.caption(
        "Academic and research demonstration only."
    )


# --------------------------------------------------
# 9. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Molecular Interaction Prediction | "
    "Python | PyTorch | Deep Learning | Streamlit"
)
