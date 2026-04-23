from concurrent.futures import ThreadPoolExecutor
import re
from io import BytesIO

import requests
import streamlit as st
from PIL import Image, UnidentifiedImageError

from recsys.config import settings
from recsys.local_backend import get_local_deployments

def print_header(text, font_size=22):
    res = f'<span style="font-size: {font_size}px;">{text}</span>'
    st.markdown(res, unsafe_allow_html=True)


@st.cache_data()
def fetch_and_process_image(image_url, width=200, height=300):
    try:
        response = requests.get(image_url)
        img = Image.open(BytesIO(response.content))
        img = img.resize((width, height), Image.LANCZOS)
        return img
    except (UnidentifiedImageError, requests.RequestException, IOError):
        return None


def process_description(description):
    details_match = re.search(r"Details: (.+?)(?:\n|$)", description)
    return details_match.group(1) if details_match else "No details available."


def get_article_feature_row(item_id, articles_fv):
    if hasattr(articles_fv, "get_feature_row"):
        article_row = articles_fv.get_feature_row(str(item_id))
        if article_row is not None:
            return article_row

    article_feature_view = articles_fv.get_feature_vector(
        {"article_id": item_id},
        return_type="pandas",
    )
    if article_feature_view is None:
        return None

    if hasattr(article_feature_view, "empty") and article_feature_view.empty:
        return None

    if hasattr(article_feature_view, "iloc"):
        return article_feature_view.iloc[0]

    return None


def get_item_image_url(item_id, articles_fv):
    article_row = get_article_feature_row(item_id, articles_fv)
    if article_row is None:
        return None

    image_url = article_row.get("image_url")
    return image_url if isinstance(image_url, str) and image_url else None


def get_item_description(item_id, articles_fv):
    article_row = get_article_feature_row(item_id, articles_fv)
    if article_row is None:
        return None

    description = article_row.get("article_description")
    return description if isinstance(description, str) and description else None


def preload_recommendation_images(item_ids, articles_fv, max_workers: int = 8):
    image_urls = {
        str(item_id): get_item_image_url(item_id, articles_fv)
        for item_id in item_ids
    }

    def fetch_one(item_id: str):
        image_url = image_urls[item_id]
        if not image_url:
            return item_id, None

        return item_id, fetch_and_process_image(image_url)

    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(image_urls)))) as executor:
        results = dict(executor.map(fetch_one, image_urls.keys()))

    return results


@st.cache_resource()
def get_deployments():
    if settings.RECSYS_BACKEND == "local":
        return get_local_deployments()

    from recsys import hopsworks_integration

    project, fs = hopsworks_integration.get_feature_store()
    ms = project.get_model_serving()
    articles_fv = fs.get_feature_view(name="articles", version=1)
    query_model_deployment = ms.get_deployment(
        hopsworks_integration.two_tower_serving.HopsworksQueryModel.deployment_name
    )
    ranking_deployment = ms.get_deployment(settings.RANKING_MODEL_TYPE)
    ranking_deployment.start(await_running=180)
    query_model_deployment.start(await_running=180)

    return articles_fv, ranking_deployment, query_model_deployment
