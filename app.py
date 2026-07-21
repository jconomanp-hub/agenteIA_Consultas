import os
import time
from langchain_community.document_loaders import CSVLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Configuración de la API Key (Asegúrate de definirla en tus variables de entorno)
# export GEMINI_API_KEY="tu-clave-api"
if "GEMINI_API_KEY" not in os.environ:
  raise ValueError(
      "❌ Error: La variable de entorno 'GEMINI_API_KEY' no está configurada."
  )

print("✅ API Key de Gemini detectada.")

# 2. Cargar el documento
FILE_PATH = "futureapplication.pdf"  # O tu archivo CSV

if not os.path.exists(FILE_PATH):
  raise FileNotFoundError(
      f"❌ No se encontró el archivo '{FILE_PATH}' en el directorio."
  )


def cargar_documento(file_path):
  ext = file_path.split(".")[-1].lower()
  if ext == "pdf":
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    print(f"📖 PDF cargado. Páginas leídas: {len(documents)}")
  elif ext == "csv":
    loader = CSVLoader(file_path)
    documents = loader.load()
    print(f"📊 CSV cargado. Registros leídos: {len(documents)}")
  else:
    raise ValueError("Formato de archivo no soportado. Usa PDF o CSV.")
  return documents


print("🔄 Procesando documento...")
documentos_brutos = cargar_documento(FILE_PATH)

# 3. Segmentación en Chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=200
)
chunks = text_splitter.split_documents(documentos_brutos)
print(f"✂️ Documento fragmentado en {len(chunks)} bloques de texto.")

# 4. Crear Base de Datos Vectorial (FAISS) con Embeddings de Gemini
print("📦 Generando embeddings y base de datos vectorial (FAISS)...")
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

batch_size = 20
vector_store = None

for i in range(0, len(chunks), batch_size):
  batch = chunks[i : i + batch_size]
  print(
      f"Procesando lote {i // batch_size + 1} de"
      f" {(len(chunks) - 1) // batch_size + 1}..."
  )

  if vector_store is None:
    vector_store = FAISS.from_documents(batch, embeddings)
  else:
    vector_store.add_documents(batch)

  if i + batch_size < len(chunks):
    time.sleep(15)  # Respetar rate limits

print("✅ Base de datos vectorial creada exitosamente.")

# 5. Configurar el LLM y la Cadena RAG
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

system_prompt = (
    "Eres un asistente inteligente experto en análisis de documentos internos"
    " corporativos.\nUsa los siguientes fragmentos de contexto recuperados para"
    " responder la pregunta.\nRealiza la traducción en español para entregar la"
    " respuesta.\nSi no sabes la respuesta o no está en el documento, di"
    " claramente que no dispones de esa información.\nMantén las respuestas"
    " claras, concisas y profesionales.\n\nContexto:\n{context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain,
)

question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# 6. Interfaz Interactiva por Consola
if __name__ == "__main__":
  print(
      "\n🤖 ¡Agente inteligente listo! Escribe tu pregunta o 'salir' para"
      " terminar.\n"
  )
  while True:
    pregunta = input("🙋‍♂️ Pregunta: ")
    if pregunta.lower() in ["salir", "exit", "quit"]:
      print("¡Hasta luego!")
      break

    try:
      respuesta = rag_chain.invoke({"input": pregunta})
      print(f"\n🤖 Respuesta del Agente:\n{respuesta['answer']}\n")
      print("-" * 60)
    except Exception as e:
      print(f"❌ Ocurrió un error al procesar la pregunta: {e}")
