import pandas as pd
from privacy import hash_account, apply_differential_privacy

def preprocess_data(file_path):
    chunks = pd.read_csv(file_path, chunksize=50000)
    processed_chunks = []

    for chunk in chunks:
        chunk['Sender_account'] = chunk['Sender_account'].apply(hash_account)
        chunk['Receiver_account'] = chunk['Receiver_account'].apply(hash_account)
        chunk['Amount'] = chunk['Amount'].apply(apply_differential_privacy)

        chunk['Is_laundering'] = chunk['Is_laundering'].astype(int)
        processed_chunks.append(chunk)

    return pd.concat(processed_chunks)
