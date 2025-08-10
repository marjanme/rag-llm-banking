import ollama

class Generator():
    def __init__(self, model="llama2"):
        self.model="llama2"

    def generate(self, 
                 query, 
                 context, 
                 system_prompt=None, 
                 max_tokens_generated=100,
                 temperature=0.7):
        if system_prompt is None:
                system_prompt = {
                    "role": "system",
                    "content": (
                        "You are a friendly virtual assistant for the bank NLB d.d.\n"
                    )
                }
        response_instruction = ("You will always be given some context.\n"
                                "Answer only if the answer can be found directly in the provided context. "
                                "If the answer is not explicitly in the context, reply exactly with: \"I don't know.\"\n"
                                "Do not use any other knowledge or try to guess. Do not answer otherwise.\n")
        rag_prompt = {"role":"user",
                      "content": f"{response_instruction}\n\nContext for the answer: \n{context}\n\nQuery: \n{query}\n" \
        }
        response = ollama.chat(model=self.model,
                               messages=[rag_prompt],
                               options={"num_predict":max_tokens_generated,
                                        "temperature":temperature})

        rag_prompt["num_tokens"] = response.prompt_eval_count

        response = {"role":"assistant",
                    "content":response.message.content,
                    "num_tokens":response.eval_count}
        
        return rag_prompt, response
    

