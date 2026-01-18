"""LLM Council - Streamlit Version
A multi-agent AI deliberation system
"""

import streamlit as st
import asyncio
import csv
import json
import hmac
from io import StringIO
from datetime import datetime
from utils.llm_providers import LLMProvider
from utils.search import WebSearch
from utils.council import CouncilDeliberation


# Page config MUST be first
st.set_page_config(
    page_title="LLM Council",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Password protection
def check_password():
    """Returns True if the user has correct credentials."""
    
    def login_submitted():
        """Checks username and password."""
        username = st.session_state.get("username", "")
        password = st.session_state.get("password", "")
        
        # Get credentials from secrets (will be set in Streamlit Cloud)
        correct_username = st.secrets.get("username", "llm council")
        correct_password = st.secrets.get("password", "prototype")
        
        if username == correct_username and hmac.compare_digest(password, correct_password):
            st.session_state["authenticated"] = True
            # Clear credentials from session
            del st.session_state["username"]
            del st.session_state["password"]
        else:
            st.session_state["authenticated"] = False

    # If already authenticated, return True
    if st.session_state.get("authenticated", False):
        return True

    # Show login form
    st.markdown("## 🔒 LLM Council Login")
    st.markdown("*Enter your credentials to access the council*")
    st.markdown("---")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.text_input(
            "Username",
            key="username",
            placeholder="Enter username"
        )
        
        st.text_input(
            "Password",
            type="password",
            key="password",
            placeholder="Enter password"
        )
        
        st.button(
            "Login",
            on_click=login_submitted,
            type="primary",
            use_container_width=True
        )
        
        # Show error if login failed
        if st.session_state.get("authenticated", None) == False:
            st.error("❌ Invalid username or password")
            st.caption("Contact your administrator if you forgot your credentials")
    
    return False


# Check authentication before showing app
if not check_password():
    st.stop()


# Minimal CSS - Only fix selectbox cursor
st.markdown("""
    <style>
    [data-baseweb="select"] {
        cursor: pointer !important;
    }
    [data-baseweb="select"] > div {
        cursor: pointer !important;
    }
    </style>
""", unsafe_allow_html=True)


# Initialize session state
if 'conversation_history' not in st.session_state:
    st.session_state.conversation_history = []
if 'current_response' not in st.session_state:
    st.session_state.current_response = None


# Sidebar - Settings
with st.sidebar:
    st.title("Council Settings")
    
    st.subheader("Council Configuration")
    
    # Get available models
    provider_models = LLMProvider.get_available_models()
    all_available_models = provider_models["OpenRouter"]
    
    # Whitelist of tested working models
    WORKING_MODELS = [
        "openai/gpt-4o",
        "openai/gpt-4-turbo",
        "openai/gpt-4o-mini",
        "anthropic/claude-3.5-sonnet",
        "anthropic/claude-3-opus",
        "anthropic/claude-3-haiku",
        "google/gemini-pro-1.5",
        "meta-llama/llama-3.1-70b-instruct",
        "meta-llama/llama-3.1-8b-instruct",
        "mistralai/mistral-large",
        "mistralai/mistral-medium"
    ]
    
    # Filter to show only working models that are available
    all_models = [model for model in all_available_models if model in WORKING_MODELS]
    
    # Fallback if no working models found
    if not all_models:
        st.error("No working models available. Please check your API configuration.")
        st.stop()
    
    # Council size
    num_members = st.slider(
        "Council Size",
        min_value=2,
        max_value=min(8, len(all_models)),
        value=min(4, len(all_models)),
        help="Number of AI models in the council"
    )
    
    # Model selection
    selected_models = st.multiselect(
        "Select Council Members",
        options=all_models,
        default=all_models[:num_members] if len(all_models) >= num_members else all_models,
        max_selections=num_members
    )
    
    # Chairman selection
    st.subheader("Chairman")
    chairman_model = st.selectbox(
        "Select Chairman",
        options=all_models,
        index=min(2, len(all_models)-1)
    )
    
    # Temperature control
    st.subheader("Temperature")
    temperature = st.slider(
        "Creativity Level",
        min_value=0.0,
        max_value=2.0,
        value=0.7,
        step=0.1,
        help="Higher values increase creativity, lower values increase precision"
    )
    
    # Web search
    st.subheader("Web Search")
    enable_search = st.checkbox("Enable Web Search", value=False)
    
    if enable_search:
        search_engine = st.selectbox(
            "Search Engine",
            ["DuckDuckGo"]
        )
        max_search_results = st.slider("Maximum Results", 3, 10, 5)
    
    # Deliberation mode
    st.subheader("Deliberation Mode")
    mode = st.radio(
        "Select Mode",
        ["Full Deliberation", "Ask + Review Only", "Chat Only"],
        help="""
        Full: All 3 stages (Individual → Review → Chairman)
        Ask + Review: Stages 1 & 2 only
        Chat: Individual responses only
        """
    )
    
    st.divider()
    
    # API Status
    with st.expander("API Status"):
        has_openrouter = bool(st.secrets.get("OPENROUTER_API_KEY"))
        if has_openrouter:
            st.success("OpenRouter API configured")
        else:
            st.error("OpenRouter API not configured")
    
    # Logout button at bottom
    st.divider()
    if st.button("🚪 Logout", use_container_width=True):
        st.session_state["authenticated"] = False
        st.rerun()


# Helper function to create download buttons
def create_download_buttons(query, responses, reviews, final_answer, key_prefix=""):
    """Create download buttons for a response"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        # TXT download
        txt_content = f"""LLM COUNCIL RESPONSE
{'='*60}

QUESTION:
{query}

{'='*60}
"""
        if final_answer and final_answer not in ["Chat mode - No final synthesis", "Review mode - No final synthesis"]:
            txt_content += f"""
FINAL ANSWER:
{final_answer}

{'='*60}
"""
        
        txt_content += "\nINDIVIDUAL RESPONSES:\n"
        for model, response in responses.items():
            txt_content += f"\n\n{model}:\n{response}\n"
        
        if reviews:
            txt_content += f"\n\n{'='*60}\n\nPEER REVIEWS:\n"
            for model, review in reviews.items():
                txt_content += f"\n\n{model} Review:\n{review}\n"
        
        st.download_button(
            label="Download TXT",
            data=txt_content,
            file_name=f"council_response_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            use_container_width=True,
            key=f"{key_prefix}txt"
        )
    
    with col2:
        # CSV download
        csv_buffer = StringIO()
        csv_writer = csv.writer(csv_buffer)
        csv_writer.writerow(['Type', 'Source', 'Content'])
        csv_writer.writerow(['Question', 'User', query])
        
        for model, response in responses.items():
            csv_writer.writerow(['Response', model.split('/')[-1], response])
        
        if reviews:
            for model, review in reviews.items():
                csv_writer.writerow(['Review', model.split('/')[-1], review])
        
        if final_answer and final_answer not in ["Chat mode - No final synthesis", "Review mode - No final synthesis"]:
            csv_writer.writerow(['Final Answer', 'Chairman', final_answer])
        
        st.download_button(
            label="Download CSV",
            data=csv_buffer.getvalue(),
            file_name=f"council_response_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True,
            key=f"{key_prefix}csv"
        )
    
    with col3:
        # JSON download
        json_data = {
            "timestamp": datetime.now().isoformat(),
            "question": query,
            "responses": {m.split('/')[-1]: r for m, r in responses.items()}
        }
        
        if reviews:
            json_data["reviews"] = {m.split('/')[-1]: r for m, r in reviews.items()}
        
        if final_answer and final_answer not in ["Chat mode - No final synthesis", "Review mode - No final synthesis"]:
            json_data["final_answer"] = final_answer
        
        st.download_button(
            label="Download JSON",
            data=json.dumps(json_data, indent=2),
            file_name=f"council_response_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True,
            key=f"{key_prefix}json"
        )
    
    with col4:
        # Markdown download
        md_content = f"""# LLM Council Response

## Question
{query}

---
"""
        
        if final_answer and final_answer not in ["Chat mode - No final synthesis", "Review mode - No final synthesis"]:
            md_content += f"""
## Final Answer
{final_answer}

---
"""
        
        md_content += "\n## Individual Responses\n\n"
        for model, response in responses.items():
            md_content += f"### {model.split('/')[-1]}\n\n{response}\n\n"
        
        if reviews:
            md_content += "\n---\n\n## Peer Reviews\n\n"
            for model, review in reviews.items():
                md_content += f"### Review by {model.split('/')[-1]}\n\n{review}\n\n"
        
        md_content += f"\n---\n\n*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n"
        
        st.download_button(
            label="Download MD",
            data=md_content,
            file_name=f"council_response_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
            mime="text/markdown",
            use_container_width=True,
            key=f"{key_prefix}md"
        )


# Main interface
st.title("LLM Council")
st.markdown("*Multi-Agent AI Deliberation System*")


# Show selected council
if selected_models:
    st.info(f"**Current Council:** {', '.join([m.split('/')[-1] for m in selected_models])}")
    st.info(f"**Chairman:** {chairman_model.split('/')[-1]}")


# Input area
query = st.text_area(
    "Enter your question:",
    height=100,
    placeholder="Ask anything... The council will deliberate and provide consensus."
)


# Run button
col1, col2 = st.columns([1, 4])
with col1:
    run_button = st.button("Run Council", type="primary", use_container_width=True)
with col2:
    clear_button = st.button("Clear History", use_container_width=True)


if clear_button:
    st.session_state.conversation_history = []
    st.session_state.current_response = None
    st.rerun()


# Main execution
if run_button and query:
    if not selected_models:
        st.error("Please select at least 2 council members.")
    elif len(selected_models) < 2:
        st.error("Please select at least 2 council members.")
    else:
        try:
            # Initialize
            searcher = WebSearch()
            council = CouncilDeliberation(
                models=selected_models,
                chairman=chairman_model,
                temperature=temperature
            )
            
            # Web search if enabled
            search_context = ""
            if enable_search:
                with st.status("Searching the web...", expanded=True):
                    st.write("Performing web search...")
                    try:
                        results = searcher.search_duckduckgo(query, max_search_results)
                        search_context = searcher.format_search_results(results)
                        st.write(f"Found {len(results)} results")
                        
                        # Show search results to user
                        if results:
                            with st.expander("View Search Results", expanded=False):
                                for i, result in enumerate(results, 1):
                                    st.markdown(f"**{i}. [{result.get('title', 'No title')}]({result.get('url', '#')})**")
                                    st.caption(result.get('snippet', 'No description available'))
                                    st.divider()
                    except Exception as search_error:
                        st.warning(f"Web search failed: {str(search_error)}")
                        st.write("Continuing with council deliberation...")
            
            # Stage 1: Individual Responses
            with st.status("Stage 1: Individual Responses", expanded=True):
                st.write("Each council member is formulating their response...")
                responses = asyncio.run(
                    council.stage1_individual_responses(query, search_context)
                )
                st.write("All responses collected")
            
            # Display Stage 1
            st.subheader("Stage 1: Individual Responses")
            tabs = st.tabs([model.split('/')[-1] for model in selected_models])
            for tab, (model, response) in zip(tabs, responses.items()):
                with tab:
                    st.markdown(response)
            
            if mode == "Chat Only":
                # Save to session state IMMEDIATELY
                st.session_state.current_response = {
                    "query": query,
                    "responses": responses,
                    "reviews": {},
                    "final_answer": "Chat mode - No final synthesis"
                }
                st.session_state.conversation_history.append(st.session_state.current_response)
                
                # Show completion message
                st.success("Chat mode complete")
                
                # SHOW DOWNLOAD BUTTONS BEFORE st.stop()
                st.markdown("---")
                st.subheader("Download Response")
                create_download_buttons(query, responses, {}, "Chat mode - No final synthesis", key_prefix="chat_")
                
                st.stop()
            
            # Stage 2: Peer Review
            with st.status("Stage 2: Peer Review", expanded=True):
                st.write("Council members are reviewing each other's responses...")
                reviews = asyncio.run(
                    council.stage2_peer_review(query, responses)
                )
                st.write("All reviews complete")
            
            # Display Stage 2
            st.subheader("Stage 2: Peer Reviews")
            with st.expander("View Reviews", expanded=False):
                for model, review in reviews.items():
                    st.markdown(f"**Review by {model.split('/')[-1]}:**")
                    st.markdown(review)
                    st.divider()
            
            if mode == "Ask + Review Only":
                # Save to session state IMMEDIATELY
                st.session_state.current_response = {
                    "query": query,
                    "responses": responses,
                    "reviews": reviews,
                    "final_answer": "Review mode - No final synthesis"
                }
                st.session_state.conversation_history.append(st.session_state.current_response)
                
                # Show completion message
                st.success("Review mode complete")
                
                # SHOW DOWNLOAD BUTTONS BEFORE st.stop()
                st.markdown("---")
                st.subheader("Download Response")
                create_download_buttons(query, responses, reviews, "Review mode - No final synthesis", key_prefix="review_")
                
                st.stop()
            
            # Stage 3: Chairman Synthesis
            with st.status("Stage 3: Chairman Synthesis", expanded=True):
                st.write("Chairman is synthesizing the final answer...")
                final_answer = asyncio.run(
                    council.stage3_chairman_synthesis(query, responses, reviews)
                )
                st.write("Final answer ready")
            
            # SAVE TO SESSION STATE FIRST (before displaying)
            st.session_state.current_response = {
                "query": query,
                "responses": responses,
                "reviews": reviews,
                "final_answer": final_answer
            }
            st.session_state.conversation_history.append(st.session_state.current_response)
            
            # Display Stage 3
            st.subheader("Final Council Answer")
            st.success(final_answer)
            
            # Download section
            st.markdown("---")
            st.subheader("Download Response")
            create_download_buttons(query, responses, reviews, final_answer, key_prefix="full_")
            
        except Exception as e:
            st.error(f"Error: {str(e)}")
            st.exception(e)
            st.info("Tip: Try selecting different models or reducing council size")


# Display current response if it exists (after rerun from download)
if st.session_state.current_response and not run_button:
    st.markdown("---")
    st.subheader("Latest Response")
    
    final = st.session_state.current_response.get('final_answer', '')
    if final and final not in ["Chat mode - No final synthesis", "Review mode - No final synthesis"]:
        st.success(final)
    else:
        st.info("Individual responses available in tabs above")
    
    st.markdown("---")
    st.subheader("Download Latest Response")
    create_download_buttons(
        st.session_state.current_response['query'],
        st.session_state.current_response['responses'],
        st.session_state.current_response.get('reviews', {}),
        st.session_state.current_response.get('final_answer', ''),
        key_prefix="latest_"
    )


# Show conversation history
if st.session_state.conversation_history:
    st.divider()
    st.subheader("Conversation History")
    for i, item in enumerate(reversed(st.session_state.conversation_history), 1):
        with st.expander(f"Query {len(st.session_state.conversation_history) - i + 1}: {item['query'][:50]}..."):
            st.markdown(f"**Question:** {item['query']}")
            
            final = item.get('final_answer', '')
            if final and final not in ["Chat mode - No final synthesis", "Review mode - No final synthesis"]:
                st.markdown(f"**Final Answer:** {final}")
            else:
                st.markdown("**Mode:** Individual responses only")
            
            # Add download buttons to history
            st.markdown("---")
            st.markdown("**Download this response:**")
            create_download_buttons(
                item['query'],
                item['responses'],
                item.get('reviews', {}),
                item.get('final_answer', ''),
                key_prefix=f"history_{i}_"
            )
