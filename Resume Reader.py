import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional
import PyPDF2
from openai import OpenAI

from dotenv import load_dotenv
load_dotenv(override=True)


class PDFReader:
    def __init__(self, api_key: Optional[str] = None):
        # PATCHED: ensure we capture the API key and validate it directly
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.api_key = api_key

        if not self.api_key:
            raise ValueError("OpenAI API key is required. Please set it in the .env file or pass it as an argument.")

        # Initialize the OpenAI client (keep as-is for your installed SDK)
        self.client = OpenAI(api_key=self.api_key)

    # PATCHED: moved helper functions into the PDFReader class as instance methods
    # Extract text from a PDF file
    def extract_text(self, pdf_path: str) -> str:
        try:
            file = Path(pdf_path)
            with open(file, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                text = ""
                for page in reader.pages:
                    # page.extract_text() can return None
                    page_text = page.extract_text() or ""
                    text += page_text + "\n"
                return text.strip()
        except Exception as e:
            raise Exception(f"Error reading PDF file: {e}")

    # Chunk text into pieces of approximately chunk_size characters
    def chunk_text(self, text: str, chunk_size: int = 4000) -> List[str]:
        words = text.split()
        chunks: List[str] = []
        current_chunk: List[str] = []
        current_size = 0

        for word in words:
            if current_size + len(word) + 1 > chunk_size and current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = [word]
                current_size = len(word)
            else:
                current_chunk.append(word)
                current_size += len(word) + 1
        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    # Summarize a list of text chunks via the OpenAI client
    def summarize_chunks(self, chunks: List[str], max_length: int = 200) -> str:
        try:
            summaries = []
            for chunk in chunks:
                # PATCHED: keep using chat completions but note token vs word mismatch
                response = self.client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": f"Summarize the following text in less than {max_length} words:\n\n{chunk}"}
                    ],
                    max_tokens=max_length,
                    temperature=0.3,
                )
                summary = response.choices[0].message.content.strip()
                summaries.append(summary)
            return "\n".join(summaries)
        except Exception as e:
            return f"Error summarizing chunks: {e}"
    


    # Summarize the PDF
    def summarize_pdf(self, pdf_path: str, max_length: int = 200, chunk_size: int = 4000) -> str:
        print(f"Summarizing PDF: {pdf_path}")
        text = self.extract_text(pdf_path)

        if not text.strip():
            return "No text found in the PDF."

        print(f"Extracted text length: {len(text)} characters")

        if len(text) <= chunk_size:
            return self.summarize_chunks([text], max_length=max_length)

        chunks = self.chunk_text(text, chunk_size=chunk_size)

        summaries = []

        for i, chunk in enumerate(chunks, 1):
            chunk_max_length = max(1, max_length // len(chunks))

            summary = self.summarize_chunks([chunk], max_length=chunk_max_length)
            summaries.append(summary)

        combined_output = "\n".join(summaries)

        if len(combined_output) > max_length:
            return self.summarize_chunks([combined_output], max_length=max_length)

        return combined_output


def main():
    parser = argparse.ArgumentParser(description="Summarize a PDF file using OpenAI API.")
    parser.add_argument("pdf_path", type=str, help="Path to the PDF file to summarize.")
    parser.add_argument("--max_length", type=int, default=200, help="Maximum length of the summary in words.")
    parser.add_argument("--chunk_size", type=int, default=4000, help="Size of text chunks for processing.")
    parser.add_argument("--api_key", type=str, default=None, help="OpenAI API key (optional).")
    parser.add_argument("--output", type=str, default=None, help="Optional output file to save the summary.")

    args = parser.parse_args()

    pdf_file = Path(args.pdf_path)
    if not pdf_file.is_file():
        print(f"Error: The file '{args.pdf_path}' does not exist.")
        sys.exit(1)
    
    try:
        reader = PDFReader(api_key=args.api_key)
        summary = reader.summarize_pdf(args.pdf_path, max_length=args.max_length, chunk_size=args.chunk_size)


        print("\nSummary:\n")
        print(summary)

        if args.output:
            output_file = Path(args.output)
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(summary)

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()


