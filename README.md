```markdown
# Company Name Extractor for Signals

This notebook contains code for extracting company names and related signals from search engine results, primarily Bing. It leverages NLP libraries like spaCy and web scraping with BeautifulSoup and aiohttp.

## Setup and Imports

This section imports all necessary libraries and initializes the spaCy model.

```python
import spacy
import urllib.parse
import aiohttp
import asyncio
import nest_asyncio
from difflib import SequenceMatcher
import urllib
from bs4 import BeautifulSoup
from collections import Counter
import pandas as pd
nest_asyncio.apply()
from tqdm import tqdm
tqdm.pandas()

# Load the spaCy model
nlp = spacy.load("en_core_web_sm")
```

We can inspect the available Named Entity Recognition (NER) labels in the loaded spaCy model.

```python
nlp.get_pipe("ner").labels
```

## Data Loading

The input data is loaded from an Excel file using pandas.

```python
input_df = pd.read_excel('/content/drive/MyDrive/Company Projects/Company Name Extractor For Signals/data/MBGH_Check.xlsx')
```

Let's look at the first few rows of the input DataFrame.

```python
input_df.head()
```

## String Formatting Utility

A helper function to format strings, ensuring proper spacing between alphanumeric characters and proper capitalization.

```python
import re

def format_string(input_str):
    # Add space before numbers if they appear after letters and after numbers if they appear before letters
    formatted_str = re.sub(r'([a-zA-Z])([0-9])', r'\1 \2', input_str)
    formatted_str = re.sub(r'([0-9])([a-zA-Z])', r'\1 \2', formatted_str)

    # Add space between camelCase words
    formatted_str = re.sub(r'([a-z])([A-Z])', r'\1 \2', formatted_str)

    # Capitalize each word properly
    formatted_str = formatted_str.title()

    return formatted_str
```

## Web Scraping Functions

These functions are designed to fetch search results from Bing asynchronously and calculate string similarity.

```python
use_gen_rand = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

# Function to fetch search results
async def fetch_bing_search(query):
    url_make = urllib.parse.quote(f"{query}")
    url = f"https://www.bing.com/search?q={url_make}"
    timeout = aiohttp.ClientTimeout(total=10)

    # Using 'async with' to ensure proper session handling
    async with aiohttp.ClientSession() as session:
        response = await session.get(url, headers=use_gen_rand, timeout=timeout)
        soup = BeautifulSoup(await response.text(), 'html.parser')

        return soup
```

A function to calculate the similarity ratio between two strings.

```python
import difflib
def get_similarity(str1, str2):
    # Create a SequenceMatcher object
    sequence_matcher = difflib.SequenceMatcher(None, str1, str2)
    # Get the similarity ratio
    return sequence_matcher.ratio()
```

This function calculates the similarity of a target word against a list of words (typically from word counts) and returns them sorted by similarity.

```python
# prompt: repet_mtop5 "apple" MAP SIMILARITY
def repet_mtop5_similarity(list_of_name,target_word):
    similarities = []
    for word, count in list_of_name:
        similarity = get_similarity(target_word, word)
        similarities.append((word.strip(), count, similarity))
    # Sort by similarity score (descending)
    similarities.sort(key=lambda x: x[2], reverse=True)
    return similarities
```

## Company Name Extraction Logic

This section contains functions for finding potential company names from search results.

First, let's demonstrate fetching and processing Bing results for a specific query.

```python
bing_result = await fetch_bing_search('apple')
bing_result_text = '*'.join(i.strip() for i in bing_result.strings if len(i.strip())>3)

#split based on special character
bing_result_text_1 = re.split(r'[^A-Za-z0-9\s\.\,]+', bing_result_text.lower())
```

Here's the raw text extracted from Bing for 'apple':

```python
bing_result_text
```

The `find_signal_name` function fetches Bing search results, extracts organization entities using spaCy, counts word frequencies, and then uses similarity to find potential company name matches.

```python
async def find_signal_name(input_cmp_name):
    bing_result = await fetch_bing_search(input_cmp_name)
    bing_result_text = '*'.join(i.strip() for i in bing_result.strings if len(i.strip())>3)

    #split based on special character
    bing_result_text_1 = re.split(r'[^A-Za-z0-9\s\.\,]+', bing_result_text.lower())

    # Process the content using spaCy NLP pipeline
    doc = nlp(str(bing_result_text_1))
    company_names = [ent.text.strip() for ent in doc.ents if ent.label_ == "ORG"]

    word_counts = Counter(bing_result_text_1)
    repet_mtop5 = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)

    print(repet_mtop5)

    results = repet_mtop5_similarity(repet_mtop5, input_cmp_name)

    abb_results = None
    if len(input_cmp_name.split())>2:
        abbrivat_name = ''.join(i[0] for i in input_cmp_name.split())
        print(f'abb- {abbrivat_name}')
        abb_results = repet_mtop5_similarity(repet_mtop5, abbrivat_name)

        results.extend(abb_results)
    return results
```

Let's re-examine the head of our input DataFrame.

```python
input_df.head()
```

Now, we can call `find_signal_name` on a sample company name.

```python
await find_signal_name('1 ML Healthcare Services Pvt Ltd')
```

## Advanced Name Matching and Cleaning

This section introduces more refined functions for matching company names from scraped text and cleaning up noisy data.

Let's set an input company name for further processing.

```python
input_cmp_name = '1.21GWS (1point21gws.com)'
```

Fetch and display Bing search results for this input.

```python
bing_result = await fetch_bing_search(input_cmp_name)
bing_result_text = '\n '.join(i.strip() for i in bing_result.strings if len(i.strip())>3)
```

```python
bing_result_text
```

The `find_matching_names` function attempts to find sentences within the scraped text that start with a word from the input company name.

```python
import re

def find_matching_names(input_name, text):
    # Split the input name into lowercase for case-insensitive comparison
    input_name_lower = input_name.lower()

    # Split the provided text into sentences by a period or other sentence delimiters
    sentences = re.split(r'[^A-Za-z0-9\s\.\,]+', text)

    # Store the matching sentences
    matched_names = []

    # Iterate over sentences and extract matches
    for sentence in sentences:
        sentence = sentence.strip()
        name_first_word = input_name_lower.split()[0].lower()
        if name_first_word in sentence.lower():
            search_namep = re.search(name_first_word, sentence, re.IGNORECASE)
            start_pos = search_namep.start()
            if search_namep:
                # Use the starting position for slicing
                matched_part = sentence[start_pos :].lower()
                matched_names.append(matched_part)

    return matched_names

# Get all sentences that match based on input name
matched_names = find_matching_names(input_cmp_name, bing_result_text)

# Display the results
print("Matched Sentences:")
for sentence in matched_names:
    print(f"  - {sentence}")

```

The `find_common_sequence` function identifies the longest common prefix of words between two strings.

```python
def find_common_sequence(input_name, text):
    # Convert both strings to lowercase for case-insensitive comparison
    input_name = input_name.lower()
    text = text.lower()

    # Use regex to extract words (sequences of alphanumeric characters) from both strings
    input_words = input_name.lower().split()
    text_words = text.lower().split()

    # print(text_words)

    # Find common words in the same sequence from both lists
    common_sequence = []
    for word_input, word_text in zip(input_words, text_words):
        if word_input == word_text:
            common_sequence.append(word_input)
        else:
            break

    if len(" ".join(common_sequence).capitalize())>2:
        return " ".join(common_sequence).capitalize()
    else:
        return None
```

Now, let's combine these functions to process the search results and find common sequences.

```python
bing_result = asyncio.run(fetch_bing_search('1.21GWS(1point21gws.com)'))
bing_result_text = '\n '.join(i.strip() for i in bing_result.strings if len(i.strip())>3)

matched_names = find_matching_names(input_cmp_name, bing_result_text)

result = [find_common_sequence(input_cmp_name, name) for name in matched_names]
word_counts = Counter(result)
count_of_list = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
final_keywords = [i for i in count_of_list if i[0]]
```

Let's see the results of `find_matching_names` with a slightly modified input.

```python
find_matching_names('1.21GWS', bing_result_text)
```

A commented-out example demonstrating `find_common_sequence`.

```python
# find_common_sequence('Apple inc apple', 'apple inc')
```

The `name_clean` function removes non-alphanumeric characters (except spaces, hyphens, commas, and periods) from a string.

```python
def name_clean(name):
    clean_name = re.sub(r'[^A-Za-z0-9\s\-\,\.]+', ' ', name)
    return clean_name
```

The `find_signal_name2` function provides a more robust way to find company name signals, incorporating name cleaning and the common sequence matching.

```python
def find_signal_name2(input_cmp_name):
    bing_result = asyncio.run(fetch_bing_search(input_cmp_name))
    bing_result_text = '\n '.join(i.strip() for i in bing_result.strings if len(i.strip())>3)

    matched_names = find_matching_names(input_cmp_name, bing_result_text)
    if not matched_names:
        input_cmp_name = name_clean(input_cmp_name)
        clean_bing_result_text = name_clean(bing_result_text)
        matched_names = find_matching_names(input_cmp_name, clean_bing_result_text)

    result = [find_common_sequence(input_cmp_name, name) for name in matched_names]
    word_counts = Counter(result)
    count_of_list = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
    final_keywords = [i for i in count_of_list if i[0]]

    # # abbrivation name
    # if ' ' in input_cmp_name:
    #     abbrivat_name = ''.join(i[0] for i in input_cmp_name.split())
    #     abbrivate_result = await find_signal_name2(abbrivat_name)
    #     final_keywords.extend(abbrivate_result)

    return final_keywords
```

Let's see the cleaned version of `bing_result_text`.

```python
clean_bing_result_text = name_clean(bing_result_text)
```

```python
clean_bing_result_text
```

Demonstrating `name_clean` on our input.

```python
name_clean('1.21GWS(1point21gws.com')
```

Now, let's apply `find_signal_name2` to our example input.

```python
find_signal_name2('1.21GWS(1point21gws.com)')
```

## Applying to the DataFrame

We can now apply the `find_signal_name2` function to the entire 'Company Name' column of our input DataFrame.

```python
test_input_df = input_df[0:]
```

```python
test_input_df['keywords'] = test_input_df['Company Name'].progress_apply(lambda x: find_signal_name2(x))
```

Here is the DataFrame with the newly added 'keywords' column.

```python
test_input_df
```

The results are then saved to a new Excel file.

```python
test_input_df.to_excel('/content/drive/MyDrive/Company Projects/Company Name Extractor For Signals/data/MBGH_Check_output.xlsx')
```

## Proxies

This section explores generating and testing fake proxy servers.

```python
import random

# Function to generate a random IP address
def generate_random_ip():
    return ".".join(str(random.randint(0, 255)) for _ in range(4))

# Function to generate a random port (usually from 1024 to 65535)
def generate_random_port():
    return random.randint(1024, 65535)

# Function to generate random fake proxies
def generate_fake_proxies(num_proxies=5):
    proxies = []
    for _ in range(num_proxies):
        ip = generate_random_ip()
        port = generate_random_port()
        proxy = f"{ip}:{port}"
        proxies.append(proxy)
    return proxies

# Generate and print random fake proxies
random_fake_proxies = generate_fake_proxies(10)
for proxy in random_fake_proxies:
    print(proxy)

```

A function to check if a generated proxy is functional.

```python
import requests

# Function to check if a proxy is working
def is_proxy_working(proxy):
    try:
        # Use a public website (like httpbin) to test the proxy
        response = requests.get('https://httpbin.org/ip', proxies={'http': proxy, 'https': proxy}, timeout=5)
        # If the request is successful and the response status code is 200, the proxy works
        if response.status_code == 200:
            return True
        else:
            return False
    except requests.exceptions.RequestException:
        # Any kind of request exception means the proxy is not working
        return False
```

Let's test the generated fake proxies.

```python
for i in random_fake_proxies:
    print(is_proxy_working(i))
```
```