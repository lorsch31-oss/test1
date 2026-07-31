"""
make_chain 시뮬레이터 - Streamlit 앱
------------------------------------
- 사이드바에서 OpenAI API Key를 직접 입력
- 화면에서 체인을 구성하는 각 스텝(에이전트 / 프롬프트)을 자유롭게 추가·수정·삭제·순서변경
- 파일을 업로드하면 청크 분할 + 임베딩으로 간단한 RAG 인덱스를 만들고,
  대화 시 관련 청크를 검색해 컨텍스트로 활용
- 최종 인터페이스는 챗봇(st.chat_message / st.chat_input) 형태

실행 방법:
    pip install -r requirements.txt
    streamlit run chain_simulator.py
"""

import io
import uuid

import numpy as np
import streamlit as st
from openai import OpenAI

# ----------------------------------------------------------------------------
# 기본 설정
# ----------------------------------------------------------------------------
st.set_page_config(page_title="make_chain 시뮬레이터", page_icon="🔗", layout="wide")

if "chain_steps" not in st.session_state:
    # 각 step: {"id": str, "type": "agent" | "prompt", "content": str, "label": str}
    st.session_state.chain_steps = [
        {
            "id": str(uuid.uuid4()),
            "type": "agent",
            "content": "당신은 친절하고 정확한 한국어 비서입니다.",
            "label": "기본 에이전트",
        }
    ]

if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role": "user"/"assistant", "content": str}]

if "rag_chunks" not in st.session_state:
    st.session_state.rag_chunks = []  # [str, ...]

if "rag_vectors" not in st.session_state:
    st.session_state.rag_vectors = None  # np.ndarray, shape (n_chunks, dim)

if "rag_filename" not in st.session_state:
    st.session_state.rag_filename = None


# ----------------------------------------------------------------------------
# 원본 로직: response / make_chain (구조를 유지하되 client, model을 인자로 받도록 수정)
# ----------------------------------------------------------------------------
def response(client: OpenAI, model: str, system: str, user: str) -> str:
    """system/user 프롬프트로 LLM 호출 (스트리밍으로 받아 최종 문자열만 반환)"""
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        stream=True,
    )
    full_response = ""
    for chunk in stream:
        delta = chunk.choices[0].delta
        content = getattr(delta, "content", None) or ""
        full_response += content
    return full_response


def make_agent(client: OpenAI, model: str, system_prompt: str):
    def LLM_agent(user_input: str) -> str:
        return response(client, model, system_prompt, user_input)

    return LLM_agent


def make_chain(*steps):
    """steps: callable(agent) 또는 str(prompt) 를 순서대로 적용"""

    def chain(user_input: str) -> str:
        current = user_input
        for step in steps:
            if callable(step):
                current = step(current)
            elif isinstance(step, str):
                current = step + "\n" + current
        return current

    return chain


# ----------------------------------------------------------------------------
# RAG 유틸리티
# ----------------------------------------------------------------------------
def extract_text_from_file(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    raw = uploaded_file.read()

    if name.endswith(".pdf"):
        try:
            from PyPDF2 import PdfReader
        except ImportError:
            st.error("PDF를 읽으려면 `pip install PyPDF2`가 필요합니다.")
            return ""
        reader = PdfReader(io.BytesIO(raw))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    # txt, md, csv 등 텍스트 계열은 그대로 디코딩
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp949", errors="ignore")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100):
    chunks = []
    start = 0
    text = text.strip()
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            break
    return [c.strip() for c in chunks if c.strip()]


def embed_texts(client: OpenAI, texts, embedding_model: str) -> np.ndarray:
    resp = client.embeddings.create(model=embedding_model, input=texts)
    vectors = [d.embedding for d in resp.data]
    return np.array(vectors, dtype=np.float32)


def cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-8)
    matrix_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8)
    return matrix_norm @ query_norm


def retrieve_relevant_chunks(client: OpenAI, embedding_model: str, query: str, top_k: int = 3):
    if st.session_state.rag_vectors is None or len(st.session_state.rag_chunks) == 0:
        return []
    query_vec = embed_texts(client, [query], embedding_model)[0]
    sims = cosine_similarity(query_vec, st.session_state.rag_vectors)
    top_idx = np.argsort(sims)[::-1][:top_k]
    return [st.session_state.rag_chunks[i] for i in top_idx]


# ----------------------------------------------------------------------------
# 사이드바: API Key & 모델 설정
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ 설정")

    api_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-...")

    chat_model = st.text_input("Chat 모델명", value="gpt-5.4")
    embedding_model = st.text_input("Embedding 모델명", value="text-embedding-3-small")

    st.divider()
    st.subheader("📎 RAG 파일 업로드")
    uploaded_file = st.file_uploader(
        "참조할 파일을 업로드하세요 (.txt, .md, .csv, .pdf)",
        type=["txt", "md", "csv", "pdf"],
    )

    col_a, col_b = st.columns(2)
    with col_a:
        chunk_size = st.number_input("청크 크기(자)", min_value=200, max_value=3000, value=800, step=100)
    with col_b:
        top_k = st.number_input("검색 청크 수", min_value=1, max_value=10, value=3, step=1)

    if uploaded_file is not None and st.button("📚 인덱싱 실행", use_container_width=True):
        if not api_key:
            st.error("API Key를 먼저 입력해주세요.")
        else:
            try:
                client_tmp = OpenAI(api_key=api_key)
                text = extract_text_from_file(uploaded_file)
                chunks = chunk_text(text, chunk_size=chunk_size)
                if not chunks:
                    st.warning("파일에서 텍스트를 추출하지 못했습니다.")
                else:
                    with st.spinner(f"{len(chunks)}개 청크 임베딩 중..."):
                        vectors = embed_texts(client_tmp, chunks, embedding_model)
                    st.session_state.rag_chunks = chunks
                    st.session_state.rag_vectors = vectors
                    st.session_state.rag_filename = uploaded_file.name
                    st.success(f"'{uploaded_file.name}' 인덱싱 완료 ({len(chunks)}개 청크)")
            except Exception as e:
                st.error(f"인덱싱 실패: {e}")

    if st.session_state.rag_filename:
        st.info(f"현재 인덱스: **{st.session_state.rag_filename}** ({len(st.session_state.rag_chunks)} 청크)")
        if st.button("🗑️ 인덱스 초기화", use_container_width=True):
            st.session_state.rag_chunks = []
            st.session_state.rag_vectors = None
            st.session_state.rag_filename = None
            st.rerun()

    use_rag = st.toggle("대화에 RAG 컨텍스트 사용", value=bool(st.session_state.rag_filename))

    st.divider()
    if st.button("🧹 대화 기록 초기화", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ----------------------------------------------------------------------------
# 메인 화면: 체인(에이전트/프롬프트) 편집 UI
# ----------------------------------------------------------------------------
st.title("🔗 make_chain 시뮬레이터")
st.caption("에이전트(시스템 프롬프트를 가진 LLM 호출)와 프롬프트(텍스트 삽입) 스텝을 조합해 체인을 구성하고, 챗봇으로 테스트해보세요.")

with st.expander("🛠️ 체인 구성 편집", expanded=True):
    steps = st.session_state.chain_steps

    for idx, step in enumerate(steps):
        with st.container(border=True):
            top_col1, top_col2, top_col3, top_col4, top_col5 = st.columns([3, 2, 1, 1, 1])
            with top_col1:
                step["label"] = st.text_input(
                    "스텝 이름", value=step["label"], key=f"label_{step['id']}"
                )
            with top_col2:
                step["type"] = st.selectbox(
                    "스텝 유형",
                    options=["agent", "prompt"],
                    index=0 if step["type"] == "agent" else 1,
                    key=f"type_{step['id']}",
                    format_func=lambda t: "🤖 에이전트 (LLM 호출)" if t == "agent" else "📝 프롬프트 (텍스트 삽입)",
                )
            with top_col3:
                if st.button("⬆️", key=f"up_{step['id']}", disabled=(idx == 0)):
                    steps[idx - 1], steps[idx] = steps[idx], steps[idx - 1]
                    st.rerun()
            with top_col4:
                if st.button("⬇️", key=f"down_{step['id']}", disabled=(idx == len(steps) - 1)):
                    steps[idx + 1], steps[idx] = steps[idx], steps[idx + 1]
                    st.rerun()
            with top_col5:
                if st.button("❌", key=f"del_{step['id']}"):
                    steps.pop(idx)
                    st.rerun()

            if step["type"] == "agent":
                step["content"] = st.text_area(
                    "시스템 프롬프트 (이 에이전트의 역할/지침)",
                    value=step["content"],
                    key=f"content_{step['id']}",
                    height=100,
                )
            else:
                step["content"] = st.text_area(
                    "삽입할 프롬프트 텍스트 (현재 입력 앞에 붙습니다)",
                    value=step["content"],
                    key=f"content_{step['id']}",
                    height=80,
                )

    if st.button("➕ 스텝 추가"):
        st.session_state.chain_steps.append(
            {
                "id": str(uuid.uuid4()),
                "type": "agent",
                "content": "",
                "label": f"스텝 {len(st.session_state.chain_steps) + 1}",
            }
        )
        st.rerun()

    st.markdown("**현재 체인 순서:** " + " → ".join(
        f"`{s['label']}({'🤖' if s['type']=='agent' else '📝'})`" for s in st.session_state.chain_steps
    ) if st.session_state.chain_steps else "_스텝이 없습니다._")


# ----------------------------------------------------------------------------
# 챗봇 인터페이스
# ----------------------------------------------------------------------------
st.subheader("💬 챗봇")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("메시지를 입력하세요...")

if user_input:
    if not api_key:
        st.error("사이드바에서 OpenAI API Key를 먼저 입력해주세요.")
    elif not st.session_state.chain_steps:
        st.error("체인에 스텝을 하나 이상 추가해주세요.")
    else:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        try:
            client = OpenAI(api_key=api_key)

            # RAG: 관련 청크 검색 후 입력에 컨텍스트로 덧붙임
            pipeline_input = user_input
            retrieved = []
            if use_rag:
                retrieved = retrieve_relevant_chunks(client, embedding_model, user_input, top_k=top_k)
                if retrieved:
                    context_block = "\n\n".join(f"[참고 {i+1}] {c}" for i, c in enumerate(retrieved))
                    pipeline_input = (
                        f"다음은 참고 문서에서 검색된 내용입니다. 답변 시 참고하세요:\n"
                        f"{context_block}\n\n"
                        f"사용자 질문: {user_input}"
                    )

            # 체인 구성: agent 스텝은 make_agent로, prompt 스텝은 문자열 그대로 전달
            built_steps = []
            for step in st.session_state.chain_steps:
                if step["type"] == "agent":
                    built_steps.append(make_agent(client, chat_model, step["content"]))
                else:
                    built_steps.append(step["content"])

            chain = make_chain(*built_steps)

            with st.chat_message("assistant"):
                with st.spinner("체인 실행 중..."):
                    final_output = chain(pipeline_input)
                st.markdown(final_output)
                if use_rag and retrieved:
                    with st.expander("🔍 참조된 컨텍스트 보기"):
                        for i, c in enumerate(retrieved):
                            st.markdown(f"**참고 {i+1}**")
                            st.text(c)

            st.session_state.messages.append({"role": "assistant", "content": final_output})

        except Exception as e:
            st.error(f"오류가 발생했습니다: {e}")
