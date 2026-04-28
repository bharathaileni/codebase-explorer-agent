"""
app.py — Codebase Explorer Agent - Streamlit UI
=================================================
A premium, conversational interface for exploring GitHub codebases
with an AI-powered agent.

Features:
  - GitHub URL input for repository indexing
  - Real-time ingestion progress
  - Conversational Q&A with agent thinking steps
  - Conversation memory across questions
  - LLM provider indicator (Gemini/Groq)
"""

import os
import json
import streamlit as st
import time

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Codebase Explorer Agent",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS — Premium Dark Theme
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Hide default header */
    header[data-testid="stHeader"] {
        background: transparent;
    }

    /* Hero title */
    .hero-title {
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #8b8fa3;
        margin-top: 4px;
        font-weight: 300;
    }

    /* Cards */
    .stat-card {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1), rgba(118, 75, 162, 0.1));
        border: 1px solid rgba(102, 126, 234, 0.2);
        border-radius: 12px;
        padding: 16px 20px;
        margin: 6px 0;
    }
    .stat-card .stat-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #667eea;
    }
    .stat-card .stat-label {
        font-size: 0.85rem;
        color: #8b8fa3;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Agent thinking steps */
    .agent-step {
        background: rgba(255, 255, 255, 0.03);
        border-left: 3px solid #667eea;
        border-radius: 0 8px 8px 0;
        padding: 12px 16px;
        margin: 8px 0;
        font-size: 0.9rem;
    }
    .agent-step .step-header {
        font-weight: 600;
        color: #667eea;
        margin-bottom: 4px;
    }
    .agent-step .step-thought {
        color: #c4c7d4;
        font-style: italic;
    }
    .agent-step .step-action {
        color: #f0a500;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
    }

    /* Chat messages */
    .chat-user {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 12px 18px;
        border-radius: 18px 18px 4px 18px;
        margin: 8px 0;
        max-width: 80%;
        margin-left: auto;
    }
    .chat-agent {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 16px 20px;
        border-radius: 18px 18px 18px 4px;
        margin: 8px 0;
        max-width: 90%;
        line-height: 1.6;
    }

    /* Provider badge */
    .provider-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .provider-gemini {
        background: rgba(66, 133, 244, 0.15);
        color: #4285f4;
        border: 1px solid rgba(66, 133, 244, 0.3);
    }
    .provider-groq {
        background: rgba(240, 165, 0, 0.15);
        color: #f0a500;
        border: 1px solid rgba(240, 165, 0, 0.3);
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        border-right: 1px solid rgba(255, 255, 255, 0.06);
    }
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #667eea;
    }

    /* Input styling */
    .stTextInput input, .stTextArea textarea {
        font-family: 'Inter', sans-serif;
        border-radius: 10px !important;
    }

    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 8px 24px !important;
        font-weight: 600 !important;
        font-family: 'Inter', sans-serif !important;
        transition: all 0.3s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4) !important;
    }

    /* Expander */
    .streamlit-expanderHeader {
        font-family: 'Inter', sans-serif;
        font-weight: 500;
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(102, 126, 234, 0.3); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================
if "repo_indexed" not in st.session_state:
    st.session_state.repo_indexed = False
if "collection_name" not in st.session_state:
    st.session_state.collection_name = None
if "repo_path" not in st.session_state:
    st.session_state.repo_path = None
if "repo_name" not in st.session_state:
    st.session_state.repo_name = None
if "repo_stats" not in st.session_state:
    st.session_state.repo_stats = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent_steps" not in st.session_state:
    st.session_state.agent_steps = {}


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown('<p class="hero-title" style="font-size:1.5rem;">🔍 Codebase Explorer</p>', unsafe_allow_html=True)
    st.markdown("---")

    # GitHub URL Input
    st.markdown("### 📦 Repository")
    github_url = st.text_input(
        "GitHub URL",
        placeholder="https://github.com/owner/repo",
        label_visibility="collapsed",
    )

    col1, col2 = st.columns(2)
    with col1:
        index_btn = st.button("🚀 Index Repo", use_container_width=True)
    with col2:
        force_reclone = st.checkbox("Re-clone", value=False)

    # Show indexed repo info
    if st.session_state.repo_indexed and st.session_state.repo_stats:
        stats = st.session_state.repo_stats
        st.markdown("---")
        st.markdown("### 📊 Indexed Repository")
        st.markdown(f"**{stats['repo_name']}**")

        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{stats['num_files']}</div>
            <div class="stat-label">Source Files</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{stats['num_chunks']}</div>
            <div class="stat-label">Code Chunks</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{stats['duration_sec']:.1f}s</div>
            <div class="stat-label">Index Time</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🧠 LLM Provider")
    from agent.llm import get_current_provider
    provider = get_current_provider()
    badge_class = "provider-gemini" if provider == "gemini" else "provider-groq"
    st.markdown(f'<span class="provider-badge {badge_class}">{provider}</span>', unsafe_allow_html=True)

    if st.session_state.messages:
        st.markdown("---")
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.agent_steps = {}
            st.rerun()


# ============================================================
# INDEXING LOGIC
# ============================================================
if index_btn and github_url:
    with st.status("Indexing repository...", expanded=True) as status:
        try:
            st.write("📥 Cloning repository...")
            from ingestion.pipeline import ingest_repository

            # Run ingestion
            st.write("🔍 Discovering and chunking source files...")
            result = ingest_repository(github_url, force_reclone=force_reclone)

            if result["num_chunks"] == 0:
                status.update(label="⚠️ No indexable files found!", state="error")
                st.error("The repository doesn't contain supported source files.")
            else:
                st.write(f"✅ Indexed {result['num_files']} files → {result['num_chunks']} chunks")
                st.write(f"⏱️ Completed in {result['duration_sec']:.1f}s")

                # Save to session
                st.session_state.repo_indexed = True
                st.session_state.collection_name = result["collection_name"]
                st.session_state.repo_path = result["repo_path"]
                st.session_state.repo_name = result["repo_name"]
                st.session_state.repo_stats = result
                st.session_state.messages = []
                st.session_state.agent_steps = {}

                status.update(label="✅ Repository indexed successfully!", state="complete")

        except Exception as e:
            status.update(label="❌ Indexing failed", state="error")
            st.error(f"Error: {e}")


# ============================================================
# MAIN CONTENT
# ============================================================
st.markdown("""
    <div style="margin-bottom: 24px;">
        <p class="hero-title">Codebase Explorer Agent</p>
        <p class="hero-subtitle">Ask questions about any GitHub repository in plain English</p>
    </div>
""", unsafe_allow_html=True)

if not st.session_state.repo_indexed:
    # Landing state — show instructions
    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        #### 1️⃣ Paste a GitHub URL
        Enter any public repository URL in the sidebar and click **Index Repo**.
        """)

    with col2:
        st.markdown("""
        #### 2️⃣ Wait for Indexing
        The system clones the repo, chunks the code intelligently, and builds a semantic index.
        """)

    with col3:
        st.markdown("""
        #### 3️⃣ Ask Questions
        Ask anything about the codebase in plain English. The agent will explore and answer.
        """)

    st.markdown("---")
    st.markdown("#### 💡 Example Questions You Can Ask")
    examples = [
        "What does this project do?",
        "How is authentication implemented?",
        "Show me the database models",
        "What API endpoints exist?",
        "How does the error handling work?",
        "Trace the flow from user login to dashboard",
    ]
    cols = st.columns(3)
    for i, example in enumerate(examples):
        with cols[i % 3]:
            st.markdown(f"```\n{example}\n```")

else:
    # Chat interface
    st.markdown(f"*Exploring: **{st.session_state.repo_name}***")
    st.markdown("---")

    # Display conversation history
    for i, msg in enumerate(st.session_state.messages):
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-user">{msg["content"]}</div>', unsafe_allow_html=True)
        else:
            # Show agent thinking steps in an expander
            msg_key = f"msg_{i}"
            if msg_key in st.session_state.agent_steps:
                steps = st.session_state.agent_steps[msg_key]
                with st.expander(f"🧠 Agent used {len(steps)} steps to answer", expanded=False):
                    for step in steps:
                        thought = step.get("thought", "")
                        action = step.get("action", "")
                        action_input = step.get("action_input", {})

                        if action:
                            st.markdown(f"""
                            <div class="agent-step">
                                <div class="step-header">Step {step['step']}</div>
                                <div class="step-thought">💭 {thought}</div>
                                <div class="step-action">🔧 {action}({json.dumps(action_input) if action_input else ''})</div>
                            </div>
                            """, unsafe_allow_html=True)

            # Display the answer
            st.markdown(msg["content"])

    # Chat input
    import json
    user_question = st.chat_input("Ask about the codebase...")

    if user_question:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": user_question})
        st.markdown(f'<div class="chat-user">{user_question}</div>', unsafe_allow_html=True)

        # Run agent
        with st.status("🧠 Agent is thinking...", expanded=True) as status:
            from agent.graph import run_agent

            step_container = st.empty()
            current_steps = []

            def on_step(step_info):
                """Callback for real-time step updates."""
                current_steps.append(step_info)
                if step_info.get("action"):
                    step_container.markdown(
                        f"**Step {step_info['step']}:** "
                        f"💭 {step_info['thought'][:100]}... → "
                        f"🔧 `{step_info['action']}`"
                    )

            try:
                result = run_agent(
                    question=user_question,
                    collection_name=st.session_state.collection_name,
                    repo_path=st.session_state.repo_path,
                    conversation_history=st.session_state.messages[:-1],  # exclude current
                    on_step=on_step,
                )

                answer = result["answer"]
                steps = result["steps"]

                # Store in session
                msg_idx = len(st.session_state.messages)
                msg_key = f"msg_{msg_idx}"
                st.session_state.agent_steps[msg_key] = steps
                st.session_state.messages.append({"role": "assistant", "content": answer})

                # Update provider display
                provider = result["provider"]
                status.update(
                    label=f"✅ Answered using {provider.title()} ({len(steps)} steps)",
                    state="complete",
                )

            except Exception as e:
                status.update(label="❌ Agent error", state="error")
                st.error(f"Error: {e}")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"Sorry, I encountered an error: {e}",
                })

        st.rerun()
