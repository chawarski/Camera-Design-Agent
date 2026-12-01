from pathlib import Path
import tomllib
from .embedder import TextEmbedder
from .slicer import Slicer
from .retriever import TextRetriever
from .table_parser_llm import TableParser
from .router import RouteQuery, RouteDecision

def main():
    print("Starting Cam Designer")

    # Config
    with Path(r"CamDesigner\config.toml").open("rb") as file:
        config = tomllib.load(file)

    if True:
            question = "Is the Virtual Serial Port installed automatically?"
            # Route query
            router = RouteQuery(chat_model=config["text_retriever"]["chat_model"])
            decision = router.route(question).route
            print(decision)
            if decision == "reject":
                print("A: This query is outside the scope.")
            elif decision == "table_lookup":
            # Answer query
                text_retriever = TextRetriever(embed_model=config["text_retriever"]["embed_model"],
                                            chat_model=config["text_retriever"]["chat_model"],
                                            k=config["text_retriever"]["k"]
                                            )
                
                print("A:" + text_retriever.answer(question, True))
            elif decision == "text_chunks":
                text_retriever = TextRetriever(embed_model=config["text_retriever"]["embed_model"],
                                            chat_model=config["text_retriever"]["chat_model"],
                                            k=config["text_retriever"]["k"]
                                            )
                
                print("A:" + text_retriever.answer(question, False))

            else:
                print("A: Unable to process query.")


    if False:
        embedder = TextEmbedder(embed_model=config["embed"]["model"], 
                                chunk_size=config["embed"]["chunk_size"], 
                                overlap=config["embed"]["overlap"])
        embedder.make_vectors()

    if False:
        # Slice document, separating it into images of tables and non-table text
        slicer = Slicer(page_start=0, page_end=335)
        slicer.slice_document()

    

    if False:
        # Convert Table Images to json and linearize to Table Data text
        # ! Takes a very long time
        table_parser = TableParser()
        table_parser.parse_tables()

    if False:
        # Slice and Embed Table Data
        slicer = Slicer(page_start=0, page_end=335)
        slicer.slice_json()
        embedder = TextEmbedder(embed_model=config["embed"]["model"])
        embedder.make_table_vectors()

if __name__ == "__main__":
    main()