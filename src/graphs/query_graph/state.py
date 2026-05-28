from typing import List, NotRequired, TypedDict


class QueryGraphState(TypedDict):
    session_id: str
    original_query: str

    history: NotRequired[list]
    message_id: NotRequired[str]
    item_names: NotRequired[List[str]]
    rewritten_query: NotRequired[str]
    answer: NotRequired[str]

    embedding_chunks: NotRequired[list]
    hyde_embedding_chunks: NotRequired[list]
    hyde_doc: NotRequired[str]
    web_search_docs: NotRequired[list]

    rrf_chunks: NotRequired[list]
    reranked_docs: NotRequired[list]

    prompt: NotRequired[str]

    is_stream: NotRequired[bool]

