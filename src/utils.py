import pandas as pd


def load_store_mapping(file_path):

    df = pd.read_excel(file_path)

    mapping = (
        df[
            [
                "store_iden_no",
                "city",
                "state"
            ]
        ]
        .drop_duplicates()
        .sort_values("store_iden_no")
    )

    return mapping