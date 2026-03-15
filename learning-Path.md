1. Pre-Retrieval: Query Transformation
Instead of searching with the user's raw text, you "clean" the query first.

Query Rewriting: Using an LLM to rephrase a poorly worded query into something more searchable.

Multi-Query Retrieval: The LLM generates 3–5 variations of the user's question. You search the database for all of them and combine the results. This helps if the user used different keywords than the document.

HyDE (Hypothetical Document Embeddings): The LLM writes a "fake" ideal answer to the user's question. You then use that fake answer to search the database. This works because vector math often finds "answer-to-answer" matches better than "question-to-answer" matches.

2. Retrieval: Better Chunking & Context
Parent-Document Retrieval: You split the text into tiny chunks (for better searching) but when a match is found, you retrieve the larger parent paragraph or the whole document. This gives the LLM better context.

Sentence Window Retrieval: You retrieve a specific sentence that matches, but you also include the 2–3 sentences immediately before and after it.

3. Post-Retrieval: Reranking
This is one of the most effective advanced steps.

The Problem: Vector stores are good at finding "related" text, but they aren't always great at finding the "most correct" text.

The Solution: You retrieve, say, 20 documents. Then, you pass them through a Cross-Encoder (Reranker)—like Cohere's Rerank. This model is much more expensive but much more accurate. It re-orders the 20 documents and picks the top 3 most relevant ones to send to the final LLM.

4. Advanced Architectures
Self-RAG: The model is trained to "critique" its own retrieval. It asks itself: "Is this retrieved info relevant?" and "Does the final answer actually match the retrieved info?"

Agentic RAG: Instead of a linear flow, you use an Agent. The agent decides: "Do I need to search the web, search the database, or just answer from memory?" It can perform multiple searches until it is satisfied with the information gathered.