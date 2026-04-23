import logging
import time
from datetime import datetime

import streamlit as st
from langchain.chains import LLMChain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

from recsys.config import settings
from recsys.devices import build_sentence_transformer

from .feature_group_updater import get_fg_updater
from .interaction_tracker import get_tracker
from .utils import (
    fetch_and_process_image,
    get_article_feature_row,
    get_item_description,
    get_item_image_url,
    preload_recommendation_images,
    print_header,
    process_description,
)

logger = logging.getLogger(__name__)
MIN_LLM_ITEMS_PER_CATEGORY = 3
MAX_LLM_ITEMS_PER_CATEGORY = 5

FEMALE_HINTS = (
    "ladieswear",
    "womens",
    "women",
    "lady",
    "lingerie",
    "mama",
    "girl",
)
MALE_HINTS = (
    "menswear",
    "men",
    "boy",
)
NEUTRAL_HINTS = (
    "sport",
    "divided",
    "accessories",
)


def initialize_llm_state():
    """Initialize all necessary session state variables for LLM recommendations"""
    if "llm_recommendations" not in st.session_state:
        st.session_state.llm_recommendations = []
    if "outfit_summary" not in st.session_state:
        st.session_state.outfit_summary = ""
    if "llm_extra_items" not in st.session_state:
        st.session_state.llm_extra_items = {}


def display_item(item_id, score, articles_fv, customer_id, tracker, source, img=None):
    """Display a single item with its interactions"""
    if img is None:
        image_url = get_item_image_url(item_id, articles_fv)
        img = fetch_and_process_image(image_url)

    if img:
        st.image(img, use_column_width=True)
        st.write(f"**🎯 Score:** {score:.4f}")

        # View Details button
        details_key = f"{source}_details_{item_id}"
        if st.button("📝 View Details", key=details_key):
            tracker.track(customer_id, item_id, "click")
            with st.expander("Item Details", expanded=True):
                description = get_item_description(item_id, articles_fv)
                st.write(process_description(description) if description else "No details available.")

        # Buy button
        buy_key = f"{source}_buy_{item_id}"
        if st.button("🛒 Buy", key=buy_key):
            # Track interaction
            tracker.track(customer_id, item_id, "purchase")

            # Insert transaction
            fg_updater = get_fg_updater()
            purchase_data = {"customer_id": customer_id, "article_id": item_id}

            if fg_updater.insert_transaction(purchase_data):
                st.success(f"✅ Item {item_id} purchased!")
                st.experimental_rerun()
            else:
                st.error("Failed to record transaction, but purchase was tracked")


def customer_recommendations(
    articles_fv,
    ranking_deployment,
    query_model_deployment,
    customer_id,
    max_retries: int = 5,
    retry_delay: int = 30,
):
    """Handle customer-based recommendations"""
    tracker = get_tracker()

    # Initialize or update recommendations
    if "customer_recs" not in st.session_state:
        st.session_state.customer_recs = []
        st.session_state.prediction_time = None

    # Only get new predictions if:
    # 1. Button is clicked OR
    # 2. No recommendations exist OR
    # 3. Customer ID changed
    if (
        st.sidebar.button("Get Recommendations", key="get_recommendations_button")
        or not st.session_state.customer_recs
        or "last_customer_id" not in st.session_state
        or st.session_state.last_customer_id != customer_id
    ):
        with st.spinner("🔮 Getting recommendations..."):
            # Format timestamp with microseconds
            current_time = datetime.now()
            formatted_timestamp = current_time.strftime("%Y-%m-%dT%H:%M:%S.%f")

            st.session_state.prediction_time = formatted_timestamp
            st.session_state.last_customer_id = customer_id

            # Get predictions from model using a retry mechanism in case of failure.
            deployment_input = [
                {"customer_id": customer_id, "transaction_date": formatted_timestamp}
            ]
            warning_placeholder = None
            for attempt in range(max_retries):
                try:
                    prediction = query_model_deployment.predict(
                        inputs=deployment_input
                    )["predictions"]["ranking"]
                    if warning_placeholder:
                        warning_placeholder.empty()
                    break
                except Exception as e:
                    if attempt < max_retries - 1:
                        warning_placeholder = st.warning(
                            f"⚠️ Failed to call the H&M recommender deployment. It's probably scaling from 0 to +1 instances, which may take 1-2 minutes. Retrying in {retry_delay} seconds..."
                        )
                        time.sleep(retry_delay)
                    else:
                        st.error(
                            f"❌ Failed to get predictions after {max_retries} retries"
                        )
                        raise e

            # Filter out purchased items
            available_items = [
                (item_id, score)
                for score, item_id in prediction
                if tracker.should_show_item(customer_id, item_id)
            ]

            # Store recommendations and extras
            st.session_state.customer_recs = available_items[:12]
            st.session_state.extra_recs = available_items[12:]

            # Track shown items
            tracker.track_shown_items(
                customer_id,
                [(item_id, score) for item_id, score in st.session_state.customer_recs],
            )

            st.sidebar.success("✅ Got new recommendations")

    # Display recommendations
    print_header("📝 Top 12 Recommendations:")

    if not st.session_state.customer_recs:
        st.warning(
            "No recommendations available. Click 'Get Recommendations' to start."
        )
        return

    visible_item_ids = [
        str(item_id)
        for item_id, _ in st.session_state.customer_recs
        if tracker.should_show_item(customer_id, item_id)
    ]
    prefetched_images = preload_recommendation_images(visible_item_ids, articles_fv)

    # Display items in 3x4 grid
    for row in range(3):
        cols = st.columns(4)
        for col in range(4):
            idx = row * 4 + col
            if idx < len(st.session_state.customer_recs):
                item_id, score = st.session_state.customer_recs[idx]
                if tracker.should_show_item(customer_id, item_id):
                    with cols[col]:
                        display_item(
                            item_id,
                            score,
                            articles_fv,
                            customer_id,
                            tracker,
                            "customer",
                            img=prefetched_images.get(str(item_id)),
                        )
                else:
                    # Replace purchased item with one from extras
                    if st.session_state.extra_recs:
                        new_item = st.session_state.extra_recs.pop(0)
                        st.session_state.customer_recs.append(new_item)
                    st.session_state.customer_recs.pop(idx)
                    st.experimental_rerun()


def get_fashion_chain(api_key):
    if settings.LLM_PROVIDER == "openai":
        logger.info("Initializing OpenAI fashion chain with model '%s'", settings.OPENAI_MODEL_ID)
        model = ChatOpenAI(
            model_name=settings.OPENAI_MODEL_ID,
            temperature=0.7,
            openai_api_key=api_key,
        )
    else:
        logger.info("Initializing Gemini fashion chain with model '%s'", settings.GEMINI_MODEL_ID)
        model = ChatGoogleGenerativeAI(
            model=settings.GEMINI_MODEL_ID,
            temperature=0.7,
            google_api_key=api_key,
        )
    template = """
    You are a fashion recommender for H&M. 
    
    Customer request: {user_input}
    
    Gender: {gender}
    
    Generate 3-5 necessary fashion items with detailed descriptions, tailored for an H&M-style dataset and appropriate for the specified gender. 
    Each item description should be specific, suitable for creating embeddings, and relevant to the gender. 
    
    STRICTLY FOLLOW the next response format:
    <emoji> <item 1 category> @ <item 1 description> | <emoji> <item 2 category> @ <item 2 description> | <emoji> <item 3 category> @ <item 3 description> | <Additional items if necessary> | <BRIEF OUTFIT SUMMARY AND STYLING TIPS WITH EMOJIS>
    
    Example for male gender:
    👖 Pants @ Slim-fit dark wash jeans with subtle distressing | 👕 Top @ Classic white cotton polo shirt with embroidered logo | 👟 Footwear @ Navy canvas sneakers with white soles | 🧥 Outerwear @ Lightweight olive green bomber jacket | 🕶️👔 Versatile casual look! Mix and match for various occasions. Add accessories for personal flair! 💼⌚
    
    Example for female gender:
    👗 Dress @ Floral print wrap dress with flutter sleeves | 👠 Footwear @ Strappy nude block heel sandals | 👜 Accessory @ Woven straw tote bag with leather handles | 🧥 Outerwear @ Cropped denim jacket with raw hem | 🌸👒 Perfect for a summer day out! Layer with the jacket for cooler evenings. Add a wide-brim hat for extra style! 💃🏻🕶️
    
    Ensure each item category has a relevant emoji, each item description is detailed, unique, and appropriate for the specified gender. 
    Make sure to take into account the gender when selecting items and descriptions. 
    The final section should provide a brief summary and styling tips with relevant emojis. Tailor your recommendations to the specified gender.
    """
    prompt = PromptTemplate(
        input_variables=["user_input", "gender"],
        template=template,
    )
    fashion_chain = LLMChain(llm=model, prompt=prompt, verbose=True)
    return fashion_chain


def get_fashion_recommendations(user_input, fashion_chain, gender):
    """Get recommendations from the LLM"""
    response = fashion_chain.run(user_input=user_input, gender=gender)
    logger.info("LLM raw response: %s", response)
    items = response.strip().split(" | ")

    outfit_summary = items[-1] if len(items) > 1 else "No summary available."
    item_descriptions = items[:-1] if len(items) > 1 else items

    parsed_items = []
    for item in item_descriptions:
        try:
            emoji_category, description = item.split(" @ ", 1)
            emoji, category = emoji_category.split(" ", 1)
            parsed_items.append((emoji, category, description))
        except ValueError:
            parsed_items.append(("🔷", "Item", item))

    logger.info("LLM parsed items: %s", parsed_items)
    logger.info("LLM outfit summary: %s", outfit_summary)

    return parsed_items, outfit_summary


def is_item_match_for_gender(item_id, articles_fv, gender: str) -> bool:
    article_row = get_article_feature_row(item_id, articles_fv)
    if article_row is None:
        return False

    searchable_text = " ".join(
        str(article_row.get(column, "")).lower()
        for column in ["index_group_name", "index_name", "section_name", "department_name"]
    )

    has_female_hint = any(token in searchable_text for token in FEMALE_HINTS)
    has_male_hint = any(token in searchable_text for token in MALE_HINTS)
    has_neutral_hint = any(token in searchable_text for token in NEUTRAL_HINTS)

    if gender.lower() == "female":
        return (has_female_hint and not has_male_hint) or (
            has_neutral_hint and not has_male_hint
        )

    return (has_male_hint and not has_female_hint) or (
        has_neutral_hint and not has_female_hint
    )


def split_llm_catalog_items(
    description: str,
    primary_items,
    fallback_items,
    customer_id: str,
    tracker,
    min_items: int = MIN_LLM_ITEMS_PER_CATEGORY,
    max_items: int = MAX_LLM_ITEMS_PER_CATEGORY,
):
    shown_items = []
    extra_items = []
    seen_item_ids = set()

    def add_from_pool(pool, fill_extras: bool):
        for item in pool:
            item_id = str(item[0])
            if item_id in seen_item_ids or not tracker.should_show_item(
                customer_id, item_id
            ):
                continue

            seen_item_ids.add(item_id)
            wrapped_item = (description, item)

            if len(shown_items) < max_items:
                shown_items.append(wrapped_item)
            elif fill_extras:
                extra_items.append(wrapped_item)

    add_from_pool(primary_items, fill_extras=True)

    if len(shown_items) < min_items:
        add_from_pool(fallback_items, fill_extras=True)

    return shown_items, extra_items


def display_llm_item(item_data, col, articles_fv, customer_id, tracker, img=None):
    """Display a single LLM recommendation item and handle interactions"""
    description, item = item_data
    item_id = str(item[0])

    if img is None:
        image_url = get_item_image_url(item_id, articles_fv)
        img = fetch_and_process_image(image_url)

    if not img:
        return False

    col.image(img, use_column_width=True)

    # View Details button
    if col.button("📝 View Details", key=f"llm_details_{item_id}"):
        tracker.track(customer_id, item_id, "click")
        with col.expander("Item Details", expanded=True):
            description = get_item_description(item_id, articles_fv)
            col.write(process_description(description) if description else "No details available.")

    # Buy button
    if col.button("🛒 Buy", key=f"llm_buy_{item_id}"):
        # Track interaction
        tracker.track(customer_id, item_id, "purchase")

        # Insert transaction
        fg_updater = get_fg_updater()
        purchase_data = {"customer_id": customer_id, "article_id": item_id}

        if fg_updater.insert_transaction(purchase_data):
            st.success(f"✅ Item {item_id} purchased!")
            return True
        else:
            st.error("Failed to record transaction, but purchase was tracked")

    return False


def display_category_items(emoji, category, items, articles_fv, customer_id, tracker):
    """Display items for a category and handle purchases"""
    st.markdown(f"## {emoji} {category}")

    if items:
        st.write(f"**Recommendation: {items[0][0]}**")

        # Calculate number of rows needed
        items_per_row = 5
        num_rows = (len(items) + items_per_row - 1) // items_per_row

        need_rerun = False
        remaining_items = []
        visible_item_ids = [
            str(item_data[1][0])
            for item_data in items
            if tracker.should_show_item(customer_id, item_data[1][0])
        ]
        prefetched_images = preload_recommendation_images(visible_item_ids, articles_fv)

        # Display items row by row
        for row in range(num_rows):
            start_idx = row * items_per_row
            end_idx = min(start_idx + items_per_row, len(items))
            row_items = items[start_idx:end_idx]

            cols = st.columns(items_per_row)

            for idx, item_data in enumerate(row_items):
                if tracker.should_show_item(customer_id, item_data[1][0]):
                    with cols[idx]:
                        if display_llm_item(
                            item_data,
                            cols[idx],
                            articles_fv,
                            customer_id,
                            tracker,
                            img=prefetched_images.get(str(item_data[1][0])),
                        ):
                            need_rerun = True
                        else:
                            remaining_items.append(item_data)

        st.markdown("---")
        return need_rerun, remaining_items
    return False, []


def llm_recommendations(articles_fv, api_key, customer_id):
    """Handle LLM-based recommendations with proper state management"""
    st.write("🤖 LLM Fashion Recommender")

    # Initialize session state
    initialize_llm_state()

    tracker = get_tracker()
    embedding_model = build_sentence_transformer(settings.FEATURES_EMBEDDING_MODEL_ID)

    # Gender selection
    gender = st.selectbox("Select gender:", ("Male", "Female"))

    # Input options
    input_options = [
        "I'm going to the beach for a week-long vacation. What items do I need?",
        "I have a formal winter wedding to attend next month. What should I wear?",
        "I'm starting a new job at a tech startup with a casual dress code. What items should I add to my wardrobe?",
        "I'm packing for a 3-day business trip with one client dinner. What should I bring?",
        "I want a smart-casual outfit for a first date at a nice restaurant.",
        "I need a comfortable airport travel outfit that still looks polished.",
        "I'm going to a summer music festival and want something stylish but practical.",
        "I need a capsule wardrobe for a rainy week in a big city.",
        "I'm attending a holiday party at work. What should I wear?",
        "I want a gym-to-brunch outfit that can work for both.",
        "Custom input",
    ]

    selected_input = st.selectbox(
        "Choose your fashion need or enter a custom one:", input_options
    )

    user_request = ""
    if selected_input == "Custom input":
        user_request = st.text_input("Enter your custom fashion need:")
    else:
        user_request = selected_input

    # Generate recommendations button
    if st.button("Get LLM Recommendations") and user_request:
        with st.spinner("Generating recommendations..."):
            try:
                fashion_chain = get_fashion_chain(api_key)
                item_recommendations, summary = get_fashion_recommendations(
                    user_request, fashion_chain, gender
                )

                # Clear previous recommendations
                st.session_state.llm_recommendations = []
                st.session_state.llm_extra_items = {}
                st.session_state.outfit_summary = summary

                for emoji, category, description in item_recommendations:
                    similar_items = get_similar_items(
                        description, embedding_model, articles_fv
                    )
                    gender_matched_items = [
                        item
                        for item in similar_items
                        if is_item_match_for_gender(item[0], articles_fv, gender)
                    ]
                    shown_items, extra_items = split_llm_catalog_items(
                        description=description,
                        primary_items=gender_matched_items,
                        fallback_items=similar_items,
                        customer_id=customer_id,
                        tracker=tracker,
                    )

                    if shown_items:
                        st.session_state.llm_recommendations.append(
                            (emoji, category, shown_items)
                        )
                        st.session_state.llm_extra_items[category] = extra_items

                        # Track shown items
                        tracker.track_shown_items(
                            customer_id, [(item[1][0], 0.0) for item in shown_items]
                        )

            except Exception as e:
                st.error(f"An error occurred: {str(e)}")
                return

    # Display outfit summary if available
    if st.session_state.outfit_summary:
        st.markdown("## 🎨 Outfit Summary")
        st.markdown(
            f"<h3 style='font-size: 20px;'>{st.session_state.outfit_summary}</h3>",
            unsafe_allow_html=True,
        )
        st.markdown("---")

    # Display recommendations by category
    updated_recommendations = []
    need_rerun = False

    for emoji, category, items in st.session_state.llm_recommendations:
        if not items:
            continue

        st.markdown(f"## {emoji} {category}")
        st.write(f"**Recommendation: {items[0][0]}**")

        # Calculate number of columns needed
        n_items = len(items)
        n_cols = min(5, n_items)
        cols = st.columns(n_cols)

        # Track which items to keep
        remaining_items = []
        category_updated = False
        visible_item_ids = [
            str(item_data[1][0])
            for item_data in items
            if tracker.should_show_item(customer_id, item_data[1][0])
        ]
        prefetched_images = preload_recommendation_images(visible_item_ids, articles_fv)

        # Display items
        for idx, item_data in enumerate(items):
            item_id = item_data[1][0]

            # Only show if not purchased
            if tracker.should_show_item(customer_id, item_id):
                with cols[idx % n_cols]:
                    # Display and handle purchase
                    was_purchased = display_llm_item(
                        item_data,
                        cols[idx % n_cols],
                        articles_fv,
                        customer_id,
                        tracker,
                        img=prefetched_images.get(str(item_id)),
                    )

                    if was_purchased:
                        # Item was purchased, try to get replacement
                        category_updated = True
                        extra_items = st.session_state.llm_extra_items.get(category, [])

                        if extra_items:
                            # Add replacement item from extras
                            new_item = extra_items.pop(0)
                            remaining_items.append(new_item)
                            st.session_state.llm_extra_items[category] = extra_items
                    else:
                        # Keep the item in display
                        remaining_items.append(item_data)

        # If we still have items to display in this category
        if remaining_items:
            updated_recommendations.append((emoji, category, remaining_items))

        if category_updated:
            need_rerun = True

        st.markdown("---")

    # Update recommendations and rerun if needed
    if need_rerun:
        st.session_state.llm_recommendations = updated_recommendations
        st.experimental_rerun()


def get_similar_items(description, embedding_model, articles_fv):
    """Get similar items based on description embedding"""
    description_embedding = embedding_model.encode(description)

    return articles_fv.find_neighbors(description_embedding, k=100)
