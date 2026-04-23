import logging
import os

import streamlit as st

from recsys.config import settings
from recsys.local_backend import get_local_customer_summary, get_local_demo_customer_ids
from recsys.ui.feature_group_updater import get_fg_updater
from recsys.ui.interaction_tracker import get_tracker
from recsys.ui.recommenders import customer_recommendations, llm_recommendations
from recsys.ui.utils import get_deployments

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_CUSTOMER_IDS = [
    "042271eb0453883c883a7f754e0dc7509058a947048b7bb2bf9a7b8e7c56a2e2",
    "a1f7201399574e78b0a1575c50e3b68d116f84e24c0f70c957083da99db6ab5f",
    "19fa659096de20f0c022b9727779e849813ccc82952b3d56e212ab18fa2c0bf3",
    "d9448c8585f1678937deb5118d95b09bf6f41fe00a65b1fb82c7d176c6bfc532",
    "b41d990c8a127dac386dd6c9f2a6ec4ac41185cd21ef2df0a952a8cbdf61ed5d",
]


def get_demo_customer_ids() -> list[str]:
    if settings.RECSYS_BACKEND == "local":
        return get_local_demo_customer_ids(limit=5)

    return DEFAULT_CUSTOMER_IDS


def initialize_page():
    """Initialize Streamlit page configuration"""
    st.set_page_config(layout="wide", initial_sidebar_state="expanded")
    st.title("👒 Fashion Items Recommender")
    st.sidebar.title("⚙️ Configuration")


def get_llm_provider_label() -> str:
    return "OpenAI" if settings.LLM_PROVIDER == "openai" else "Gemini"


def get_llm_api_key_from_settings() -> str | None:
    if settings.LLM_PROVIDER == "openai":
        if settings.OPENAI_API_KEY and settings.OPENAI_API_KEY.get_secret_value():
            return settings.OPENAI_API_KEY.get_secret_value()
        return None

    if settings.GEMINI_API_KEY and settings.GEMINI_API_KEY.get_secret_value():
        return settings.GEMINI_API_KEY.get_secret_value()
    return None


def get_llm_api_env_var() -> str:
    return "OPENAI_API_KEY" if settings.LLM_PROVIDER == "openai" else "GEMINI_API_KEY"


def initialize_services():
    """Initialize tracker, updater, and deployments"""
    tracker = get_tracker()
    fg_updater = get_fg_updater()

    logger.info("Initializing deployments...")
    with st.sidebar:
        with st.spinner("🚀 Starting Deployments..."):
            articles_fv, ranking_deployment, query_model_deployment = get_deployments()
        st.success("✅ Deployments Ready")

        # Stop deployments button
        if st.button(
            "⏹️ Stop Deployments", key="stop_deployments_button", type="secondary"
        ):
            ranking_deployment.stop()
            query_model_deployment.stop()
            st.success("Deployments stopped successfully!")

    return tracker, fg_updater, articles_fv, ranking_deployment, query_model_deployment


def show_customer_profile(customer_id: str):
    if settings.RECSYS_BACKEND != "local":
        return

    summary = get_local_customer_summary(customer_id)
    with st.sidebar.expander("👤 Customer Profile", expanded=True):
        if not summary:
            st.warning("No local profile found for this customer.")
            return

        st.caption("Quick context for judging whether the recommendations fit this sampled customer.")
        col1, col2 = st.columns(2)
        col1.metric("Age", int(summary["age"]) if summary["age"] is not None else "-")
        col2.metric("Purchases", summary["purchase_count"])

        st.write(f"**Age group:** {summary['age_group'] or 'Unknown'}")
        st.write(f"**Club status:** {summary['club_member_status'] or 'Unknown'}")
        st.write(f"**Unique items bought:** {summary['unique_items']}")
        st.write(f"**Last purchase date:** {summary['last_purchase_date'] or 'Unknown'}")


def show_interaction_dashboard(tracker, fg_updater, page_selection):
    """Display interaction data and controls"""
    with st.sidebar.expander("📊 Interaction Dashboard", expanded=True):
        st.caption(
            "This shows interactions recorded during the current app session. "
            "When recommendations are shown, they are first tracked as `ignore` "
            "(score 0). Clicks become score 1 and purchases become score 2."
        )
        if page_selection == "LLM Recommendations":
            provider_label = get_llm_provider_label()
            api_key = get_llm_api_key_from_settings()
            if not api_key:
                api_key = st.text_input(
                    f"🔑 {provider_label} API Key:",
                    type="password",
                    key=f"{settings.LLM_PROVIDER}_api_key",
                )
            if api_key:
                os.environ[get_llm_api_env_var()] = api_key
            else:
                st.warning(
                    f"⚠️ Please enter {provider_label} API Key for LLM Recommendations"
                )
            st.divider()

        interaction_data = tracker.get_interactions_data()

        col1, col2, col3 = st.columns(3)
        total = len(interaction_data)
        clicks = len(interaction_data[interaction_data["interaction_score"] == 1])
        purchases = len(interaction_data[interaction_data["interaction_score"] == 2])

        col1.metric("Total", total)
        col2.metric("Clicks", clicks)
        col3.metric("Purchases", purchases)

        st.dataframe(interaction_data, hide_index=True)
        fg_updater.process_interactions(tracker, force=True)


def handle_llm_page(articles_fv, customer_id):
    """Handle LLM recommendations page"""
    llm_api_env_var = get_llm_api_env_var()
    if llm_api_env_var in os.environ:
        llm_recommendations(articles_fv, os.environ[llm_api_env_var], customer_id)
    else:
        st.warning(
            f"Please provide your {get_llm_provider_label()} API Key in the Interaction Dashboard"
        )


def process_pending_interactions(tracker, fg_updater):
    """Process interactions immediately"""
    fg_updater.process_interactions(tracker, force=True)


def main():
    # Initialize page
    initialize_page()

    # Initialize services
    tracker, fg_updater, articles_fv, ranking_deployment, query_model_deployment = (
        initialize_services()
    )

    # Select customer
    customer_id = st.sidebar.selectbox(
        "👤 Select Customer:", get_demo_customer_ids(), key="selected_customer"
    )
    show_customer_profile(customer_id)

    # Page selection
    page_options = ["Customer Recommendations", "LLM Recommendations"]
    page_selection = st.sidebar.radio("📑 Choose Page:", page_options)

    # Process any pending interactions with notification
    process_pending_interactions(tracker, fg_updater)

    # Interaction dashboard with OpenAI API key field
    show_interaction_dashboard(tracker, fg_updater, page_selection)

    # Handle page content
    if page_selection == "Customer Recommendations":
        customer_recommendations(
            articles_fv, ranking_deployment, query_model_deployment, customer_id
        )
    else:  # LLM Recommendations
        handle_llm_page(articles_fv, customer_id)


if __name__ == "__main__":
    main()
