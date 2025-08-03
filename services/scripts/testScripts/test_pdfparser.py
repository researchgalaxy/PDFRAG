from services.scripts.pdfParser.pdfParser import DocumentProcessor, ProcessingRequest
import logging
# Configure logger (optional: for cleaner console output)
logging.basicConfig(level=logging.INFO)

def main():
    # Instantiate the Document Processor
    processor = DocumentProcessor()

    # Define file path
    file_path = "F:/ALLLLMPROJECTS/PDFRAG/data/TinyLLama.pdf"

    # Create a processing request (you can modify flags)
    request = ProcessingRequest(
        extract_images=True,
        extract_tables=True,
        extract_math=False,  # Assuming no complex math for now
        ocr_images=True,
        chunk_strategy="title",
        max_chunk_size=1000
    )

    # Process the document
    print(f"Processing file: {file_path}")
    processed_content = processor.process_document(file_path, request)
    print(f"Returned length: {len(processed_content)}")

    # Output results
    print(f"\nTotal Elements Extracted: {len(processed_content)}\n")
    for idx, element in enumerate(processed_content):
        print(f"Element {idx+1}:")
        print(f"  Type: {element.type}")
        print(f"  Content: {element.content[:200]}...")  # Truncate long content
        print(f"  Metadata: {element.metadata}")
        print()

if __name__ == "__main__":
    main()