from loader import load_documents


def main():
    for doc in load_documents():
        print(f"{doc.source_name}: {len(doc.text)} символов")


if __name__ == "__main__":
    main()
