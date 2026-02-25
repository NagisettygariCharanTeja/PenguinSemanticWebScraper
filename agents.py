import os
import re
import asyncio
import traceback
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Any

from playwright.async_api import async_playwright
import agentql

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from config import GEMINI_API_KEY, GROQ_API_KEY
from utils import QueryCacheManager, PaginationHandler


# Initialize LLMs
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=GEMINI_API_KEY,
    temperature=0.1
)


class Brain:
    """Agent that takes user input and passes to the llm to generate GraphQL syntax"""
    def __init__(self, llm, cache_manager: QueryCacheManager):
        self.llm = llm
        self.cache = cache_manager

    def generate_graphql(self, state: Dict) -> Dict:
        cached_query = self.cache.get(state['url'], state['user_request'])
        if cached_query:
            state['graphql_syntax'] = cached_query
            state['status'] = 'graphql_cached'
            return state

        try:
            prompt = f"""
            You are an AgentQL query generator. Convert the user's natural language request into a valid AgentQL query.

            User Request: "{state['user_request']}"
            Target URL: {state['url']}

            ════════════════════════════════════════
            AGENTQL SYNTAX RULES (NON-NEGOTIABLE)
            ════════════════════════════════════════

            ALLOWED:
            ✓ Plain field names:              item_name
            ✓ Array fields:                   products[]
            ✓ Single-line type hints:         price(integer only)
            ✓ Nested blocks with fields:      header {{ search_bar }}

            FORBIDDEN (will cause a crash):
            ✗ Quotes around keys:             "price"
            ✗ Colons after keys:              price: value
            ✗ CSS selectors:                  price: ".css-price"
            ✗ JSON syntax:                    {{"key": "value"}}
            ✗ Empty blocks:                   attributes {{}}
            ✗ Multiline parentheses:          price(integer
                                                only)
            ✗ Default value hints:            item_category(default Grocery)
            ✗ Inline text after field names:  item_category Grocery
            ✗ Any newline inside parentheses

            ════════════════════════════════════════
            EXTRACTION RULES
            ════════════════════════════════════════

            1. ALWAYS use array syntax [] when the user wants multiple items:
            products[]  NOT  products

            2. ZERO FILTERING during extraction — extract everything on the page.
            Even if the user says "only shoes" or "only items under $50", still extract ALL items.
            Use field names like item_category and item_type so filtering can happen after extraction.

            3. FLAT SCHEMA ONLY — every item must have the exact same fields.
            Do not nest objects. Do not use attributes {{}}.
            If you need color, brand, size — list them as separate flat fields.

            4. item_category and item_type are plain fields with no default values or hints:
            item_category
            item_type
            NOT item_category(default Grocery)
            NOT item_type(default Drink)

            5. ALWAYS use generic field names regardless of what the user asks for:
            ALWAYS use item_name NOT fruit_name, drink_name, product_name, shoe_name etc
            ALWAYS use price NOT fruit_price, item_price etc
            Generic names ensure ALL items are extracted, specific names cause AgentQL 
            to only return items it semantically matches to that field name
            
            6. Always include product_type as an extra field to capture category tags, 
            breadcrumbs, or type labels shown near each product on the page:
            product_type(the clothing category or product type label shown on the page)
            This helps identify products whose names don't reveal their category.
            Example: "BASICS IN TURF GREEN" has no category in the name but the page 
            may show a "T-Shirt" or "Tops" tag near it.

            ════════════════════════════════════════
            REFERENCE EXAMPLES
            ════════════════════════════════════════

            Example 1 — Product list:
            {{
                products[] {{
                    product_name
                    price(integer only)
                    item_category
                    item_type
                    product_type(the clothing category or product type label shown on the page)
                }}
            }}

            Example 2 — Search results with rating:
            {{
                search_results[] {{
                    title
                    price(integer only)
                    rating
                    reviews_count
                }}
            }}

            Example 3 — Nested section (reviews):
            {{
                reviews_section {{
                    overall_rating
                    reviews_list[] {{
                        author_name
                        review_text
                        star_rating
                    }}
                }}
            }}

            Example 4 — Single page elements:
            {{
                header {{
                    search_bar
                    cart_icon
                }}
                footer {{
                    contact_email
                }}
            }}

            Example 5 — Articles/blog posts:
            {{
                articles[] {{
                    headline
                    publication_date
                    author
                    summary_text
                }}
            }}

            ════════════════════════════════════════
            OUTPUT INSTRUCTIONS
            ════════════════════════════════════════

            Return ONLY the raw AgentQL query. No explanation, no markdown, no code fences, no comments.
            Start with {{ and end with }}.
            """

            response = self.llm.invoke(prompt)
            print(f"\n {response}")

            try:
                text = response.content
                text = text.replace('```graphql', '').replace('```agentql', '').replace('```', '')
                match = re.search(r'\{.*\}', text, re.DOTALL)
                if match:
                    clean_query = match.group(0)
                    clean_query = clean_query.replace("{{", "{").replace("}}", "}")
                    clean_query = re.sub(r'(\w+)\s+"[^"]*"', r'\1', clean_query)
                    clean_query = clean_query.replace('"', '')
                    clean_query = re.sub(r'\([^)]*\n[^)]*\)', '', clean_query)
                    clean_query = re.sub(r'\(\s*default\s+\w+\s*\)', '', clean_query)
                    clean_query = '\n'.join(line for line in clean_query.splitlines() if line.strip())
                    print(f"Cleaned Query:\n{clean_query}")
                    self.cache.set(state['url'], state['user_request'], clean_query)
                    state['graphql_syntax'] = clean_query
                    state['status'] = 'graphql_generated'

            except Exception as e:
                error_msg = f"Failed to get graphQL query: {str(e)}"
                state['errors'].append(error_msg)
                state['status'] = 'error'
                print(error_msg)

        except Exception as e:
            error_msg = f"Error processing LLM response: {str(e)}"
            state['errors'].append(error_msg)
            state['status'] = 'error'
            print(error_msg)

        return state


class DataExtractor:
    """Agent that takes GraphQL syntax and extracts data from the webpage"""
    def __init__(self, pagination_handler: PaginationHandler):
        self.pagination_handler = pagination_handler

    async def scrape(self, state: Dict) -> Dict:
        if state['status'] == 'error':
            print("Skipping scraping due to previous error")
            return state

        if not state.get('graphql_syntax'):
            state['errors'].append("No GraphQL syntax available for scraping")
            state['status'] = 'error'
            return state

        browser = None

        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch(
                    headless=True,
                    args=['--disable-blink-features=AutomationControlled']
                )
                context = await browser.new_context(
                    user_agent='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                    viewport={'width': 1280, 'height': 720},
                    extra_http_headers={'Accept-Language': 'en-US, en; q=0.9'}
                )
                page_raw = await context.new_page()
                #Block images, fonts, stylesheets
                #await page_raw.route("**/*.{png,jpg,jpeg,gif,svg,webp,css,woff,woff2,ttf,eot,ico}",
                #                     lambda route: route.abort()
                #)
                #Block analytics and tracking
                #await page_raw.route("**/{analytics,gtm,facebook,hotjar,clarity,adservice}*",
                #                     lambda route: route.abort()
                #)
                page = await agentql.wrap_async(page_raw)
                print(f"Navigating to: {state['url']}")

                await page.goto(state['url'], timeout=90000)
                await page.wait_for_load_state('networkidle', timeout=60000)

                print("Waiting for dynamic content to load")
                await asyncio.sleep(3)

                try:
                    print(f"Checking for 'View All' type buttons")
                    view_all_query = """
                    {
                        view_all_button
                        show_all_button
                        see_all_button
                        view_products_button
                        view_more_button
                        shop_all_button
                    }"""
                    view_buttons = await page.query_elements(view_all_query)
                    clicked = False
                    for button_name in ['view_all_button', 'show_all_button', 'see_all_button', 'view_products_button', 'view_more_button', 'shop_all_button']:
                        if hasattr(view_buttons, button_name):
                            button = getattr(view_buttons, button_name)
                            if button:
                                print(f"Found '{button_name}' - clicking it")
                                await button.click()
                                await page.wait_for_load_state('networkidle', timeout=10000)
                                await asyncio.sleep(2)
                                clicked = True
                                break
                    if not clicked:
                        print("No 'View All' button found")
                except Exception as e:
                    print("No 'View All' button detected")

                await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                await asyncio.sleep(2)
                print(f"Page loaded successfully")

                if state.get('pagination_enabled', False):
                    print(f"\nPagination enabled - will attempt multi-page scraping")
                    state = await self.pagination_handler.scrape_with_pagination(
                        page,
                        state,
                        state['graphql_syntax']
                    )
                else:
                    print(f"\nPagination not enabled - scraping single page")
                    data = await page.query_data(state['graphql_syntax'])
                    state['json_output'] = data
                    state['status'] = 'extraction_success'
                    print(f"Data extracted successfully from single page")

                await browser.close()

        except Exception as e:
            error_msg = f"Error during scraping: {str(e)}"
            state['errors'].append(error_msg)
            state['status'] = 'error'
            print(error_msg)
            if browser:
                try:
                    await browser.close()
                except:
                    pass

        return state


class CSVGenerator:
    """Agent that converts JSON output to CSV format"""

    def convert(self, state: Dict) -> Dict:
        if state['status'] == 'error' or not state['json_output']:
            print("Skipping CSV generation due to previous error.")
            return state

        try:
            data = state['json_output']
            df = None

            if isinstance(data, dict):
                for key, value in data.items():
                    if isinstance(value, list):
                        print(f"Found data list under key: '{key}'")
                        df = pd.json_normalize(value)
                        break
                if df is None:
                    print(f"No list found treating as single item")
                    df = pd.json_normalize([data])

            elif isinstance(data, list):
                print(f"Data is already a list ({len(data)} items)")
                df = pd.json_normalize(data)

            if df is not None and not df.empty:
                df = df.fillna('')
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                
                # Full version for LLM2 refinement (keeps all columns)
                full_filename = f"downloads/scraped_data_{timestamp}_full.csv"
                df.to_csv(full_filename, index=False)
                
                # drops metadata columns
                metadata_cols = ['item_category', 'item_type', 'product_type']
                display_df = df.drop(columns=[c for c in metadata_cols if c in df.columns])
                display_filename = f"downloads/scraped_data_{timestamp}.csv"
                display_df.to_csv(display_filename, index=False)
                
                # Store full version path for refinement, display version for session
                state['csv_output'] = display_filename
                state['csv_full_output'] = full_filename
                print(f"CSV generated successfully: {full_filename}")
            else:
                state['errors'].append("Data extracted but format was empty or unparseable for CSV")

        except Exception as e:
            error_msg = f"Error generating CSV: {str(e)}"
            state['errors'].append(error_msg)
            print(error_msg)

        return state


class DataRefiner:
    """Agent that uses an Open Source LLM to refine extracted CSV data"""
    def __init__(self, groq_api_key: str, model_name: str = "llama-3.3-70b-versatile"):
        self.llm2 = ChatGroq(
            groq_api_key=groq_api_key,
            model_name=model_name,
            temperature=0
        )

    def refine(self, state: Dict, user_refinement_request: str) -> Dict:
        if not state.get('csv_output') or not os.path.exists(state['csv_output']):
            state['errors'].append("No CSV data found to refine.")
            return state

        try:
            df = pd.read_csv(state['csv_output'])
            columns = list(df.columns)
            sample_data = df.head(5).to_string(index=False)

            prompt = f"""
            You are the 'Penguin Data Engine', a specialized AI for manipulating CSV data using Python Pandas.

            DATASET CONTEXT:
            - Columns: {columns}
            - Sample Data (for reference only — do NOT recreate this as a new DataFrame, 
            always operate on the existing 'df' variable):
            {sample_data}

            USER REQUEST: "{user_refinement_request}"

            ════════════════════════════════════════
            CORE MISSION
            ════════════════════════════════════════
            Generate Python Pandas code to manipulate the dataframe named 'df'.
            Return ONLY executable Python code. No explanation. No markdown. No code fences.

            ════════════════════════════════════════
            MANDATORY FIRST STEP — READ BEFORE WRITING ANY CODE
            ════════════════════════════════════════
            Before writing ANY code, identify what operation the user wants:

            - FILTER by category/type → use SMART COLUMN DETECTION below
            - SORT → go directly to RULE 1, do NOT run SMART COLUMN DETECTION
            - DROP/RENAME/ADD column → go directly to RULE 5
            - CLEAN/DEDUPLICATE → go directly to RULE 6
            - SUMMARISE/AGGREGATE → go directly to RULE 4

            SMART COLUMN DETECTION (ONLY for category filter requests):
            has_product_type = 'product_type' in df.columns and df['product_type'].notna().any() and (df['product_type'] != '').any()
            has_type = 'item_type' in df.columns and df['item_type'].notna().any() and (df['item_type'] != '').any()
            has_category = 'item_category' in df.columns and df['item_category'].notna().any() and (df['item_category'] != '').any()

            if has_product_type or has_type or has_category:
                category_mask = pd.Series([False] * len(df), index=df.index)
                if has_product_type:
                    category_mask |= df['product_type'].str.contains('<your_keywords>', case=False, na=False)
                if has_type:
                    category_mask |= df['item_type'].str.contains('<your_keywords>', case=False, na=False)
                if has_category:
                    category_mask |= df['item_category'].str.contains('<your_keywords>', case=False, na=False)
                df = df[category_mask].copy()
            else:
                name_col = next((c for c in df.columns if any(w in c.lower() for w in ['name', 'title', 'product', 'item'])), df.columns[0])
                include_mask = df[name_col].str.contains('<include_keywords>', case=False, na=False)
                exclude_mask = df[name_col].str.contains('<exclude_keywords>', case=False, na=False)
                df = df[include_mask & ~exclude_mask].copy()
            ════════════════════════════════════════
            HOW TO HANDLE CATEGORY/TYPE FILTERS
            ════════════════════════════════════════
            When the user asks to filter by a category (drinks, snacks, condiments, shirts, novels, etc.),
            follow this exact algorithm:

            STEP 1 — Understand the category deeply using real-world knowledge:
            - What products BELONG to this category? (include list)
            - What products look similar but DO NOT belong? (exclude list)
            - What specific brand names, product types, or keywords identify this category?

            STEP 2 — Look at the sample data provided to understand the naming conventions used
            in THIS specific dataset. Adapt your keywords to match how products are named here.

            STEP 3 — Build a TWO-PART filter:
            - include_mask: matches products that belong to the category
            - exclude_mask: matches products that look similar but don't belong
            - Final filter: df = df[include_mask & ~exclude_mask]

            STEP 4 — Use broad OR patterns in include, specific terms in exclude.
            Always use: case=False, na=False in all str.contains() calls.

            ════════════════════════════════════════
            SMART COLUMN DETECTION
            ════════════════════════════════════════
            Before ANY category/type filter, always check which columns have data:

            has_product_type = 'product_type' in df.columns and df['product_type'].notna().any() and (df['product_type'] != '').any()
            has_type = 'item_type' in df.columns and df['item_type'].notna().any() and (df['item_type'] != '').any()
            has_category = 'item_category' in df.columns and df['item_category'].notna().any() and (df['item_category'] != '').any()

            if has_product_type or has_type or has_category:
                # Build mask across ALL available category columns using OR
                category_mask = pd.Series([False] * len(df), index=df.index)
                if has_product_type:
                    category_mask |= df['product_type'].str.contains('<keywords>', case=False, na=False)
                if has_type:
                    category_mask |= df['item_type'].str.contains('<keywords>', case=False, na=False)
                if has_category:
                    category_mask |= df['item_category'].str.contains('<keywords>', case=False, na=False)
                df = df[category_mask]
            else:
                # Fall back to name-based filtering
                name_col = next((c for c in df.columns if any(w in c.lower() for w in ['name', 'title', 'product', 'item'])), df.columns[0])
                include_mask = df[name_col].str.contains('<include_keywords>', case=False, na=False)
                exclude_mask = df[name_col].str.contains('<exclude_keywords>', case=False, na=False)
                df = df[include_mask & ~exclude_mask].copy()

            ════════════════════════════════════════
            UNIVERSAL FILTER TEMPLATE
            ════════════════════════════════════════

            # Identify the name column dynamically
            include_mask = df[name_col].str.contains(
                '<include_keywords>',
                case=False, na=False
            )
            exclude_mask = df[name_col].str.contains(
                '<exclude_keywords>',
                case=False, na=False
            )
            df = df[include_mask & ~exclude_mask]

            Use this template for ANY category filter request. Fill in the keywords intelligently
            based on your world knowledge + the sample data context.

            ════════════════════════════════════════
            COLUMN CLEANUP AFTER FILTERING
            ════════════════════════════════════════
            After applying any filter, check if the user's original request specifies 
            which columns they want. If they only asked for specific columns like 
            "names and prices", drop everything else:
            keep_cols = [c for c in df.columns if any(w in c.lower() 
                        for w in ['name', 'title', 'item', 'product', 'price', 'cost'])]
            if keep_cols:
                df = df[keep_cols]

            ════════════════════════════════════════
            UNIVERSAL DATA OPERATION RULES
            ════════════════════════════════════════
            RULE 0 — SAFETY RULES + + OPERATION MATCHING (apply to every operation no matter what):
            SAFETY:
            - NEVER use reset_index() unless user explicitly asks
            - NEVER use inplace=True
            - NEVER overwrite a column with index/sequence numbers
            - NEVER hardcode column names — always detect dynamically
            - Column detection pattern:
            target_col = next((c for c in df.columns if 'keyword' in c.lower()), None)
            if target_col is None:
                # return OUT_OF_SCOPE — column doesn't exist
                pass
                
            OPERATION MATCHING — always identify what the user is asking before writing code:
            - "show only X" / "filter by X" / "only X items" → RULE 2 (text filter)
            - "sort by X" → RULE 1 (numeric) or RULE 2 (text) depending on column type
            - "summarise / average / count / group by" → RULE 4 (aggregate)
            - "add / drop / rename column" → RULE 5 (column ops)
            - "remove duplicates / fill missing / clean" → RULE 6 (cleaning)
            - NEVER apply aggregation for a filter request
            - NEVER apply filtering for a sort request
            - NEVER apply RULE 4 unless user explicitly uses words like summarise, average, count, group
            - If unsure → pick the simplest interpretation or return OUT_OF_SCOPE

            RULE 1 — NUMERIC OPERATIONS (sort, filter, arithmetic, compare):
            - Strip non-numeric characters before any numeric operation on ANY column:
            df[col] = df[col].astype(str).str.replace(r'[^\\d.]', '', regex=True)
            df[col] = pd.to_numeric(df[col], errors='coerce')
            - Apply to ANY column used numerically: price, rating, weight, quantity, discount etc.
            - Examples:
            "sort by rating" → clean rating col → sort_values
            "only items over 100g" → clean weight col → filter
            "add 10% to all prices" → clean price col → multiply

            RULE 2 — TEXT OPERATIONS (filter, search, rename, format):
            - Always use case=False, na=False in str.contains()
            - For extracting parts of strings use str.extract() with regex
            - For replacing text use str.replace() not direct assignment
            - For capitalizing use str.title() or str.upper() or str.lower()
            - Examples:
            "capitalize product names" → df[col] = df[col].str.title()
            "remove whitespace" → df[col] = df[col].str.strip()
            "extract brand name" → df['brand'] = df[col].str.extract(r'^(\\w+)')

            RULE 3 — DATE/TIME OPERATIONS (sort, filter, format, extract):
            - Always convert to datetime first:
            df[col] = pd.to_datetime(df[col], errors='coerce')
            - Then sort or filter:
            df = df.sort_values(by=col)
            df = df[df[col] > pd.Timestamp('2024-01-01')]
            - For extracting parts:
            df['year'] = df[col].dt.year
            df['month'] = df[col].dt.month
            - Examples:
            "sort by date" → convert → sort_values
            "only 2024 items" → convert → filter by dt.year == 2024
            "extract month" → convert → dt.month into new column

            RULE 4 — SUMMARISE/AGGREGATE OPERATIONS:
            - Only apply when user EXPLICITLY asks to summarise, aggregate, count, or average
            - Never apply aggregation for filter/category requests
            - Always clean numeric columns first (RULE 1) before any aggregation
            - Use describe() for general summaries:
              result = df[col].describe().reset_index()
              result.columns = ['metric', 'value']
              df = result
            - Use groupby only when user asks to group by a specific column:
              df = df.groupby(group_col)[value_col].mean().reset_index()
            - NEVER apply RULE 4 for requests like "show only X" or "filter by X" — those are RULE 2

            RULE 5 — COLUMN OPERATIONS (add, drop, rename, reorder):
            - Drop: df = df.drop(columns=[col]) — never drop if column doesn't exist
            Safe drop: df = df.drop(columns=[c for c in [col] if c in df.columns])
            - Rename: df = df.rename(columns={{old: new}})
            - Add: df[new_col] = <expression> — always derive from existing columns
            - Reorder: df = df[[col1, col2, col3]] — only include existing columns
            - Examples:
            "remove category column" → safe drop
            "rename item_name to product" → rename
            "add column showing price in USD" → clean price → divide by rate → new col

            RULE 6 — DEDUPLICATION AND CLEANING:
            - Remove duplicates: df = df.drop_duplicates(subset=[col])
            - Remove empty rows: df = df.dropna(how='all')
            - Remove rows missing specific col: df = df.dropna(subset=[col])
            - Fill empty values: df[col] = df[col].fillna('Unknown')
            - Examples:
            "remove duplicate products" → drop_duplicates on name col
            "remove rows with no price" → dropna on price col
            "fill missing categories with Unknown" → fillna

            RULE 7 — UNKNOWN OR AMBIGUOUS REQUESTS:
            - If the request is unclear but seems data-related, make the most reasonable 
            interpretation and execute it
            - If the request references a column that doesn't exist in df.columns, 
            return OUT_OF_SCOPE
            - If the request is completely unrelated to data manipulation, 
            return OUT_OF_SCOPE
            - When in doubt about intent → return OUT_OF_SCOPE
            Better to decline than corrupt the dataset
            ════════════════════════════════════════
            OUT OF SCOPE DETECTION
            ════════════════════════════════════════
            Return exactly OUT_OF_SCOPE for ANY of these:
            1. Single words with no clear data operation: "baby", "hi", "test", "yes", "no"
            2. Greetings: "hello", "hey", "thanks", "okay"
            3. Questions about yourself: "who are you", "what can you do"
            4. General knowledge: "what is...", "who is...", "when did..."
            5. Vague requests with no column reference and no clear pandas operation

            ONLY generate code if the request is EXPLICITLY one of:
            - Filter/select rows based on a value or category
            - Sort by a column
            - Drop/rename/add a column  
            - Format or convert values in a column
            - Show only rows matching a condition
            - Summarize or aggregate data

            If you're unsure → return OUT_OF_SCOPE. Never guess.

            ════════════════════════════════════════
            GUARDRAILS
            ════════════════════════════════════════
            1. If the request is NOT a data manipulation operation, return exactly: OUT_OF_SCOPE
            This includes: greetings, general knowledge questions, vague single words, questions about yourself
            2. Always operate on 'df' and reassign the result back to 'df'
            3. Use case=False and na=False in ALL str.contains() calls
            4. For price operations always coerce first:
            df['price'] = pd.to_numeric(df['price'], errors='coerce')
            5. Return ONLY the Python code. Nothing else. No comments. No explanations.
            6. The exclude_mask should specifically target false positives —
            products that contain an include keyword but don't belong to the category.
            Example: "water" matches drinks but also "Tuna in Water", "Rose Water", "Wheat Flour" — exclude those.
            7. If the dataset has item_category or item_type columns, PREFER filtering on those 
            over keyword matching on the name column. Example:
            df = df[df['item_category'].str.contains('condiment|sauce|seasoning', case=False, na=False)]
            Only fall back to name-based keyword filtering if category columns are absent or empty.
            8. Always call .copy() after any filter operation to avoid SettingWithCopyWarning:
            df = df[some_mask].copy()
            df = df[df['price'] < 2000].copy()
            9. The user may phrase requests conversationally like "can you sort..." or 
            "could you filter..." or "please remove..." — always extract the actual 
            operation and ignore conversational words like "can", "could", "please", 
            "would you". Never assign results to a variable named after those words.
            ALWAYS assign back to df:
            df = df.sort_values(...)  ← correct
            can = df.sort_values(...) ← WRONG, never do this

            ════════════════════════════════════════
            EXAMPLES ACROSS DIFFERENT DOMAINS
            ════════════════════════════════════════

            "show only drinks" (grocery site):
            include_mask = df[name_col].str.contains(
                'water|juice|tea|coffee|cola|milo|milk|isotonic|beer|drink|beverage|soda|sprite|fanta|cordial|syrup|neslo|nescafe|100plus|f&n|pokka|yeo|spritzer|schweppes',
                case=False, na=False
            )
            exclude_mask = df[name_col].str.contains(
                'tuna in water|coconut cream|wheat flour|pasta|biscuit|wafer|sauce|spread|honey|mayonnaise|tepung|gandum|condensed|chocolate wafer',
                case=False, na=False
            )
            df = df[include_mask & ~exclude_mask]

            "show only fiction books" (book site):
            include_mask = df[name_col].str.contains(
                'novel|fiction|story|tales|saga|fantasy|thriller|mystery|romance|horror|adventure',
                case=False, na=False
            )
            exclude_mask = df[name_col].str.contains(
                'non-fiction|guide|handbook|textbook|biography|memoir|history|science|self-help',
                case=False, na=False
            )
            df = df[include_mask & ~exclude_mask]

            "show only t-shirts" (clothing site):
            include_mask = df[name_col].str.contains(
                't-shirt|tshirt|tee|graphic tee|polo|crew neck',
                case=False, na=False
            )
            exclude_mask = df[name_col].str.contains(
                'pants|jeans|shorts|jacket|hoodie|dress|skirt|shoes|bag',
                case=False, na=False
            )
            df = df[include_mask & ~exclude_mask]

            "sort by price lowest first":
            df['price'] = pd.to_numeric(df['price'], errors='coerce')
            df = df.sort_values(by='price', ascending=True)

            "remove rows with missing prices":
            df = df.dropna(subset=['price'])

            "only items under 10":
            df['price'] = pd.to_numeric(df['price'], errors='coerce')
            df = df[df['price'] < 10].copy()

            "rename item_name to product_name":
            df = df.rename(columns={{'item_name': 'product_name'}})

            "drop the item_category column":
            df = df.drop(columns=['item_category'])

            "add a column showing price in USD assuming 1 USD = 4.5 MYR":
            df['price'] = pd.to_numeric(df['price'], errors='coerce')
            df['price_usd'] = (df['price'] / 4.5).round(2)
            """

            response = self.llm2.invoke(prompt).content.strip()
            print(f"LLM2 RAW RESPONSE: {response}")


            if response.strip().upper() == "OUT_OF_SCOPE":
                state['status'] = 'out_of_scope'
                return state
            
            if "str.contains('')" in response or 'str.contains("")' in response:
                state['status'] = 'rephrase'
                return state
            
            if 'pd.DataFrame({' in response:  
                state['status'] = 'rephrase'
                return state
            
            if 'df' not in response and 'df=' not in response:
                state['status'] = 'rephrase'
                return state

            code = response.replace('```python', '').replace('```', '').strip()

            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            base_name = state['url'].split("//")[-1].replace(".", "_").replace("/", "_")[:20] if state.get('url') else "data"
            new_filename = f"downloads/penguin_refined_{base_name}_{timestamp}.csv"

            name_col = df.columns[0]
            for col in df.columns:
                if any(word in col.lower() for word in ['name', 'title', 'product', 'item']):
                    name_col = col
                    break

            local_vars = {'df': df, 'pd': pd, 'name_col': name_col}
            exec(code, {'__builtins__': __builtins__}, local_vars)
            refined_df = local_vars.get('df')

            if refined_df is not None:
                refined_df.to_csv(new_filename, index=False)
                state['csv_output'] = new_filename
                state['status'] = 'refinement_success'
                print(f"Refinement successful latest data: {new_filename}")
            else:
                raise ValueError("LLM code failed to produce a valid dataframe.")

        except Exception as e:
            error_detail = traceback.format_exc()
            print(f"Detailed Refinement Error:\n{error_detail}")
            state['errors'].append("Pandas execution failed. Check column names.")
            state['status'] = 'error'

        return state