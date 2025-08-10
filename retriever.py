from storage import Storage

class Retriever():

    def __init__(self):
        self.db = Storage()


    def retrieve_relevant_records(self, query, num_records=3):
        retrieved_records = self.db.retrieve(query, num_records)
        retrieved_records["documents"][0]
        return retrieved_records["documents"][0]
