from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty
import pandas as pd

ep = ElementProperty.from_preset("magpie")

def featurize_system(df):
    compositions = []

    for c in df["composition"]:
        try:
            compositions.append(Composition(c))
        except:
            compositions.append(None)

    valid_mask = [c is not None for c in compositions]
    df = df[valid_mask]
    compositions = [c for c in compositions if c is not None]

    features = ep.featurize_many(compositions)

    X = pd.DataFrame(features)
    y = df["zT"].values

    return X, y