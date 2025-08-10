import chromadb
from datetime import datetime
from sentence_transformers import SentenceTransformer




class Storage():

    def __init__(self, db_path="chroma_db", collection="nlb"):
        self.client = chromadb.PersistentClient(path=db_path)

        self.embedding_func=SentenceTransformer("all-MiniLM-L6-v2")

        self.collection = self.client.get_or_create_collection(
            name="nlb",
            embedding_function=None,
            metadata={
                "description": "nlb collection for demo purposes",
                "created": str(datetime.now())
            }
        )

    def add(self, documents, metadatas, ids=None):
        if ids is None:
            ids = [ str(abs(hash(document))) for document in documents]

        self.collection.add(ids=ids, 
                            embeddings = self.embedding_func.encode(documents),
                            documents=documents,
                            metadatas=metadatas
        )    
        print(f"Added {len(ids)} records.")
    
    def retrieve(self, query, num_records=3):
        query_embed = self.embedding_func.encode([query])
        retrieved_records = self.collection.query(
            query_embeddings=query_embed,
            n_results=num_records,
            include=["documents","metadatas","distances"]) 
        return retrieved_records



if __name__ == "__main__":
    documents = [
    "Opening a personal account at NLB d.d. requires a valid ID, proof of address, and a minimum initial deposit. The process can be completed at any branch or online. New clients receive access to online banking and a free debit card. Processing usually takes one to two business days.",
    "NLB d.d. offers multiple types of savings accounts with competitive interest rates. You can choose between fixed-term and flexible savings. Interest is calculated daily and paid out monthly. Customers can open a savings account online or in person, and can monitor their progress through the NLB mobile app.",
    "NLB d.d. provides a range of mortgage loans to help customers purchase a home. Fixed and variable interest rates are available. To apply, clients must submit proof of income, employment contract, and property details. The approval process generally takes up to two weeks, depending on documentation.",
    "For lost or stolen debit cards, NLB d.d. customers should immediately call the 24/7 customer support hotline or use the mobile app to block their card. A replacement card can be issued within five business days. Customers are not liable for unauthorized transactions reported promptly.",
    "NLB d.d. supports international transfers in multiple currencies. To send funds abroad, customers need the recipient’s IBAN and SWIFT code. Transfer fees depend on destination and currency. Most transfers are processed within two to three business days, though exact timing can vary based on intermediary banks.",
    ]

    metadatas = [
        {"doc_id": 1, "topic": "account_opening", "service_type": "personal_account", "channel": "branch/online"},
        {"doc_id": 2, "topic": "savings", "service_type": "savings_account", "channel": "online/in_person"},
        {"doc_id": 3, "topic": "loans", "service_type": "mortgage", "channel": "branch"},
        {"doc_id": 4, "topic": "cards", "service_type": "debit_card", "channel": "support/app"},
        {"doc_id": 5, "topic": "international_transfer", "service_type": "transfer", "channel": "branch/online"},
    ]

    storage = Storage()
    storage.add(documents,metadatas)
