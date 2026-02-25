import hashlib
import json
import asyncio
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse, urlencode, parse_qs, urlunparse


class QueryCacheManager:
    """Manages caching of AgentQL queries to reduce LLM API costs"""
    def __init__(self):
        self._cache = {}
        self._stats = {
            'hits': 0,
            'misses': 0,
            'size': 0
        }

    def _generate_cache_key(self, url: str, user_request: str) -> str:
        parsed = urlparse(url)
        canonical_url = f"{parsed.netloc}{parsed.path}"
        normalized_request = user_request.lower().strip()
        cache_input = f"{canonical_url}|{normalized_request}"
        cache_key = hashlib.sha256(cache_input.encode()).hexdigest()[:16]
        return cache_key

    def get(self, url: str, user_request: str) -> Optional[str]:
        cache_key = self._generate_cache_key(url, user_request)
        if cache_key in self._cache:
            self._stats['hits'] += 1
            print(f"Cache hit for key: {cache_key} saved llm call")
            return self._cache[cache_key]
        else:
            self._stats['misses'] += 1
            print(f"Cache miss for key: {cache_key} will call LLM")
            return None

    def set(self, url: str, user_request: str, query: str) -> None:
        cache_key = self._generate_cache_key(url, user_request)
        if cache_key not in self._cache:
            self._stats['size'] += 1
        self._cache[cache_key] = query
        print(f"Cached query for key: {cache_key}")

    def get_stats(self) -> Dict:
        if self._stats['hits'] + self._stats['misses'] > 0:
            hit_rate = self._stats['hits'] / (self._stats['hits'] + self._stats['misses'])
        else:
            hit_rate = 0.0
        return {
            **self._stats,
            'hit_rate': f"{hit_rate:.1%}"
        }

    def clear(self) -> None:
        self._cache.clear()
        self._stats = {
            'hits': 0,
            'misses': 0,
            'size': 0
        }
        print("Cache cleared and statistics reset")


class PaginationHandler:
    """Handles multi-page scraping with intelligent pagination detection"""
    def __init__(self):
        pass

    def _create_item_signature(self, item: Dict) -> str:
        signature_string = json.dumps(item, sort_keys=True)
        return hashlib.sha256(signature_string.encode()).hexdigest()

    async def detect_pagination_element(self, page) -> Optional[Dict]:
        try:
            pagination_query = """
            {
                pagination {
                    next_button
                    load_more_button
                    page_links[]
                }
            }
            """
            result = await page.query_elements(pagination_query)
            if hasattr(result, 'pagination') and result.pagination:
                pagination = result.pagination
                if hasattr(pagination, 'next_button') and pagination.next_button:
                    print("Found next button")
                    return {'type': 'next_button', 'element': pagination.next_button}
                elif hasattr(pagination, 'load_more_button') and pagination.load_more_button:
                    print("Found load more button")
                    return {'type': 'load_more', 'element': pagination.load_more_button}
                elif hasattr(pagination, 'page_links') and pagination.page_links:
                    page_links = pagination.page_links
                    clickable_links = []
                    for link in page_links:
                        if hasattr(link, 'to_dict'):
                            link_dict = link.to_dict()
                            if link_dict.get('attributes', {}).get('href'):
                                clickable_links.append(link)
                    if clickable_links:
                        print(f"Found {len(clickable_links)} page links")
                        return {'type': 'numbered', 'element': clickable_links[0]}
        except Exception as e:
            print(f"Error detecting pagination: {str(e)}")
        return None

    def _extract_items_from_response(self, data: Any) -> List[Dict]:
        items = []
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, list):
                    if len(value) == 0:
                        print(f"Empty list found under key '{key}' no items on this page")
                        return []
                    items = value
                    print(f"Found data under key: '{key}'")
                    if len(items) > 500:
                        print(f"Large page detected: {len(items)} items")
                        print("This may take some time!")
                    elif len(items) > 200:
                        print(f"Moderately large page: {len(items)} items")
                    return items
            return []
        elif isinstance(data, list):
            items = data
            print(f"Data is already a list ({len(items)} items)")
            if len(items) > 500:
                print(f"Large page detected: {len(items)} items")
                print("This may take some time!")
            elif len(items) > 200:
                print(f"Moderately large page: {len(items)} items")
        else:
            print(f"Unexpected data type: {type(data)}")
        return items

    async def scrape_with_pagination(self, page, state, query: str):
        print(f"PAGINATION ENABLED: Will scrape up to {state['max_pages']} pages")
        state['current_page'] = 1
        state['all_items'] = []
        state['seen_items'] = set()

        parsed = urlparse(state['url'])

        while state['current_page'] <= state['max_pages']:
            page_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}?page={state['current_page']}"
            print(f"Scraping page {state['current_page']}: {page_url}")

            try:
                await page.goto(page_url, timeout=90000)
                try:
                    await page.wait_for_load_state('domcontentloaded', timeout=15000)
                    await page.wait_for_load_state('networkidle', timeout=10000)
                except Exception:
                    print("Network didn't reach idle — proceeding anyway")

                await asyncio.sleep(1)
                await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                await asyncio.sleep(1)

                data = await page.query_data(query)
                print(f"DEBUG - Raw data type: {type(data)}")
                print(f"DEBUG - Data keys: {data.keys() if isinstance(data, dict) else 'Not a dict'}")
                if isinstance(data, dict):
                    for key, value in data.items():
                        print(f"DEBUG - Key '{key}': type={type(value)}, len={len(value) if isinstance(value, list) else 'N/A'}")

                items = self._extract_items_from_response(data)
                print(f"Found {len(items)} items on page {state['current_page']}")

                new_items = []
                for item in items:
                    signature = self._create_item_signature(item)
                    if signature not in state['seen_items']:
                        state['seen_items'].add(signature)
                        new_items.append(item)
                print(f"{len(new_items)} new items (filtered {len(items) - len(new_items)} duplicates)")

                # No new items = site has no more pages
                if len(new_items) == 0:
                    print(f"No new items on page {state['current_page']} — stopping pagination")
                    state['status'] = 'pagination_complete'
                    break

                state['all_items'].extend(new_items)

                # Check if we've hit max pages
                if state['current_page'] >= state['max_pages']:
                    print(f"Reached max page limit of {state['max_pages']} — stopping")
                    state['status'] = 'pagination_max_reached'
                    break

                state['current_page'] += 1

            except Exception as e:
                error_msg = f"Error scraping page {state['current_page']}: {str(e)}"
                state['errors'].append(error_msg)
                state['status'] = 'pagination_error'
                print(error_msg)
                break

        print(f"Pagination complete. Total items collected: {len(state['all_items'])}")
        state['json_output'] = state['all_items']
        return state