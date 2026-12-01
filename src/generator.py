
import os
import time

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

from google.api_core.exceptions import (
    ServiceUnavailable,
    ResourceExhausted,
    DeadlineExceeded,
    InternalServerError
)

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env file")


# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.3
)


# Prompt Template
prompt = ChatPromptTemplate.from_template("""
You are a helpful document question-answering assistant.

Answer the user's question using ONLY the information
provided in the context.

If the answer is not available in the context,
clearly state that the information is not found
in the uploaded documents.

Context:
{context}

Question:
{question}

Answer:
""")


# Generate Answer with Retry Handling
def generate_answer(question, context):

    chain = prompt | llm

    max_retries = 3

    for attempt in range(max_retries):

        try:
            response = chain.invoke({
                "context": context,
                "question": question
            })

            # Extract response content
            content = response.content

            # Handle list-based response content
            if isinstance(content, list):

                answer = "\n".join(
                    block["text"]
                    for block in content
                    if isinstance(block, dict)
                    and block.get("type") == "text"
                    and isinstance(block.get("text"), str)
                )

            else:
                answer = content

            return answer.strip() if isinstance(answer, str) else str(answer)

        # Handle API quota exceeded (429)
        except ResourceExhausted as e:

            raise RuntimeError(
                "Gemini API daily quota exceeded. "
                "Please try again after the quota resets "
                "or upgrade your API plan."
            ) from e

        # Handle temporary API errors
        except (
            ServiceUnavailable,
            DeadlineExceeded,
            InternalServerError
        ) as e:

            if attempt < max_retries - 1:

                wait_time = 2 ** (attempt + 1)

                print(
                    f"Gemini API temporarily unavailable. "
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)

            else:
                raise RuntimeError(
                    f"Gemini API failed after {max_retries} attempts: {e}"
                ) from e

        # Handle other unexpected errors
        except Exception as e:

            raise RuntimeError(
                f"Error generating answer: {e}"
            ) from e
