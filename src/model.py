
import torch
import torch.nn as nn


class MolecularInteractionCNN(nn.Module):
    """
    Two-branch CNN for drug-target binding
    affinity prediction.

    Branch 1: Drug SMILES sequence
    Branch 2: Protein amino acid sequence

    Output: Predicted binding affinity (pKd)
    """

    def __init__(
        self,
        drug_vocab_size,
        protein_vocab_size,
        embedding_dim=64,
        num_filters=64,
        dropout=0.3
    ):

        super().__init__()

        # --------------------------------
        # DRUG BRANCH
        # --------------------------------

        self.drug_embedding = nn.Embedding(
            num_embeddings=drug_vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )

        self.drug_cnn = nn.Sequential(

            nn.Conv1d(
                in_channels=embedding_dim,
                out_channels=num_filters,
                kernel_size=5,
                padding=2
            ),

            nn.ReLU(),

            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(
                in_channels=num_filters,
                out_channels=num_filters,
                kernel_size=5,
                padding=2
            ),

            nn.ReLU(),

            nn.AdaptiveMaxPool1d(1)
        )

        # --------------------------------
        # PROTEIN BRANCH
        # --------------------------------

        self.protein_embedding = nn.Embedding(
            num_embeddings=protein_vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )

        self.protein_cnn = nn.Sequential(

            nn.Conv1d(
                in_channels=embedding_dim,
                out_channels=num_filters,
                kernel_size=7,
                padding=3
            ),

            nn.ReLU(),

            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(
                in_channels=num_filters,
                out_channels=num_filters,
                kernel_size=7,
                padding=3
            ),

            nn.ReLU(),

            nn.AdaptiveMaxPool1d(1)
        )

        # --------------------------------
        # COMBINED PREDICTION NETWORK
        # --------------------------------

        self.regression_network = nn.Sequential(

            nn.Linear(
                num_filters * 2,
                128
            ),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(
                128,
                64
            ),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(
                64,
                1
            )
        )

    def forward(self, drug, protein):

        # Drug sequence embedding
        drug_features = self.drug_embedding(drug)

        # Conv1D expects (batch, channels, sequence length)
        drug_features = drug_features.transpose(1, 2)

        drug_features = self.drug_cnn(drug_features)

        drug_features = drug_features.squeeze(-1)

        # Protein sequence embedding
        protein_features = self.protein_embedding(protein)

        protein_features = protein_features.transpose(1, 2)

        protein_features = self.protein_cnn(protein_features)

        protein_features = protein_features.squeeze(-1)

        # Combine both branches
        combined_features = torch.cat(
            [drug_features, protein_features],
            dim=1
        )

        # Predict affinity
        prediction = self.regression_network(
            combined_features
        )

        return prediction.squeeze(1)
