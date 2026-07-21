# 🤖 Agente de Inteligencia Artificial para Consulta de Documentos (RAG)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jconomanp-hub/agenteIA_Consultas/blob/main/ProyALura_JuanCo%C3%B1oman_Agente.ipynb)

Solución basada en Inteligencia Artificial desarrollada para que colaboradores de una empresa consulten documentos corporativos mediante lenguaje natural, impulsada por **Google Gemini**, **LangChain** y **FAISS**.

---

## 🏗️ 1. Arquitectura de la Solución
1. **Carga y Fragmentación:** Lectura de archivos PDF con `PyPDF` y división inteligente en bloques de texto (`RecursiveCharacterTextSplitter`).
2. **Embeddings y Vector Store:** Conversión de texto a vectores numéricos utilizando `GoogleGenerativeAIEmbeddings` e indexación local mediante `FAISS`.
3. **Generación Aumentada por Recuperación (RAG):** Recuperación de contexto relevante combinada con `Gemini 2.5-flash` para entregar respuestas precisas en español.
4. **Despliegue:** Preparado para ejecución local, Google Colab y despliegue en la nube de **Oracle Cloud Infrastructure (OCI)**.

---

## 💬 2. Ejemplo de Consulta y Respuesta

* **Pregunta:** `¿Qué es QKD?`
* **Respuesta del Agente:** 
  > QKD (Quantum Key Distribution) es un método para intercambiar claves de cifrado que se basa en las propiedades de la mecánica cuántica... Garantiza la detección inmediata si un intruso intercepta la clave.

---

## 🚀 3. Instrucciones de Ejecución

1. **Clonar el repositorio:**
   ```bash
   git clone [https://github.com/jconomanp-hub/agenteIA_Consultas.git](https://github.com/jconomanp-hub/agenteIA_Consultas.git)
   cd agenteIA_Consultas
