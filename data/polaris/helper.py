from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')


def compute_ecfp(smiles, radius=2, nBits=2048):
    """Compute ECFP (Morgan fingerprint) as a binary vector."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(nBits, dtype=int)  # fallback for invalid SMILES
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nBits)
    arr = np.zeros((nBits,), dtype=int)
    AllChem.DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def compute_count_ecfp(smiles, radius=2, nBits=2048):
    """Compute count ECFP (number of substructure occurrences)"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(nBits, dtype=int)
    fp = AllChem.GetMorganFingerprint(mol, radius)
    arr = np.zeros(nBits, dtype=int)
    for bit_id, count in fp.GetNonzeroElements().items():
        arr[bit_id % nBits] = count
    return arr

    
def tanimoto_similarity_matrix(fps):
    """
    Compute the Tanimoto similarity matrix for a set of ECFP fingerprints.

    Args:
        fps (np.ndarray): shape (n_molecules, n_bits), binary fingerprints

    Returns:
        sim_matrix (np.ndarray): shape (n_molecules, n_molecules), Tanimoto similarities
    """
    # fps = np.array(fps)  # already 0/1 from compute_ecfp
    intersection = np.dot(fps, fps.T)
    bit_count = fps.sum(axis=1)
    union = bit_count[:, None] + bit_count[None, :] - intersection
    sim_matrix = intersection / np.maximum(union, 1e-10)
    np.fill_diagonal(sim_matrix, 1.0)  # self-similarity
    return sim_matrix




def cosine_similarity_matrix(fps):
    from sklearn.metrics.pairwise import cosine_similarity
    return cosine_similarity(fps)

    