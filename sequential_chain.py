from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

load_dotenv()

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")

# os.environ['LANGSMITH_PROJECT'] = 'Sequential_chain'

llm = ChatMistralAI(model = "mistral-small-latest" , mistral_api_key = MISTRAL_API_KEY , temperature= 0.7).with_config(
    {"run_name": "Mistral Small Model"}
)


prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
).with_config(
    {"run_name": "Generate Report Prompt"}
)

prompt2 = PromptTemplate(
    template='Generate a 5 bullet pointer summary from the following text \n {text}',
    input_variables=['text']
).with_config(
    {"run_name": "Generate Summary Prompt"}
)

parser = StrOutputParser().with_config(
    {"run_name": "String Output Parser"}
)

chain = prompt1 | llm | parser | prompt2 | llm | parser

config = {
    'tags' : ["LLM sequential app" , "topic summarizer"],
    'metadata' : {'llm_model' : 'chatMistralAi' , 'temperature' : 0.7}
}

result = chain.invoke({'topic': 'Ai in pakistan'}, config = config)

print(result)
