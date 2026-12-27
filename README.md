# Unveiling the Android App Market: Google Play Store Analysis

## OASIS INFOBYTE Data Analytics Internship – Level 2, Task 4

## Project Overview

This project focuses on performing a comprehensive data analysis of the Google Play Store ecosystem using Python. The study examines the distribution of Android applications across different categories, application ratings, installation patterns, application sizes, pricing structures and user feedback. The project uses two separate datasets containing Google Play Store application information and user reviews. The analysis involves data inspection, data cleaning, exploratory data analysis, data visualisation and sentiment analysis to understand the relationship between applications and user preferences.

The main purpose of this project is to understand the characteristics of the Android application market and identify meaningful patterns that can help developers make informed decisions before launching a new application. The analysis also examines how users respond to applications through written reviews and how positive, neutral and negative feedback varies across different app categories.

## Project Objective

The objective of this project is to analyse the Google Play Store ecosystem by cleaning real-world application data, examining application categories, understanding rating and installation trends, analysing free and paid applications, estimating revenue across categories and evaluating user sentiment through review analysis. The project applies Python-based analytical techniques to convert raw datasets into meaningful insights that can support application developers, businesses and digital product planners.

## Technology Stack

Python is used as the primary programming language for data processing, analysis and visualisation. Pandas and NumPy are used for data manipulation, numerical operations and preprocessing. Matplotlib and Seaborn are used to create graphical representations of the findings. TextBlob is used for sentiment analysis of user reviews. Plotly is used to create interactive visualisations, and Google Colab or Jupyter Notebook provides the working environment for executing the analysis.

## Dataset Description

### Google Play Store Apps Dataset

The application dataset contains information about Android applications available on the Google Play Store. It includes application names, categories, ratings, number of reviews, application size, number of installations, application type, price, content rating, genres, last updated date, current version and minimum Android version. These variables provide the foundation for analysing application popularity, market competition, pricing patterns and user ratings.

The dataset is loaded separately and examined before cleaning. Numerical variables such as ratings, reviews, installations and prices are converted into appropriate numerical formats. Application size is also standardised into megabytes to make comparisons easier.

### Google Play Store User Reviews Dataset

The user reviews dataset contains written feedback submitted by users for different applications. It includes application names, translated review text, sentiment labels, sentiment polarity and sentiment subjectivity. This dataset is used to examine customer feedback and understand the general attitude of users towards applications.

The review dataset is processed separately before being connected with application categories. TextBlob is used to calculate sentiment polarity and classify reviews into positive, negative and neutral categories.

## Project Workflow

The project follows a complete data analysis workflow beginning with dataset loading and initial inspection. Data cleaning is performed to address missing values, duplicate records, incorrect data types and inconsistent numerical formats. Exploratory data analysis is then conducted to understand application categories, ratings, sizes, installations and prices. Sentiment analysis is performed on user reviews, followed by a category-wise comparison of customer feedback. Finally, visualisations and summary findings are used to develop insights for application developers.

---

# 1. Importing Libraries and Loading Datasets

The first stage of the project involves importing the required Python libraries and loading both CSV files. The ZIP archive containing the datasets is extracted, and the application and review datasets are loaded independently into Pandas DataFrames.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import zipfile
import os
import glob

from google.colab import files

# Upload the ZIP file
uploaded = files.upload()

# Identify the uploaded ZIP file
zip_file = next(iter(uploaded))

# Extract the ZIP archive
extract_path = '/content/playstore_data'

with zipfile.ZipFile(zip_file, 'r') as zip_ref:
    zip_ref.extractall(extract_path)

# Locate both CSV files
apps_path = glob.glob(
    extract_path + '/**/googleplaystore.csv',
    recursive=True
)[0]

reviews_path = glob.glob(
    extract_path + '/**/googleplaystore_user_reviews.csv',
    recursive=True
)[0]

# Load datasets separately
apps = pd.read_csv(apps_path)
reviews = pd.read_csv(reviews_path)

print("Apps Dataset Shape:", apps.shape)
print("Reviews Dataset Shape:", reviews.shape)

display(apps.head())
display(reviews.head())
```

# 2. Data Exploration and Initial Inspection

Data exploration is performed to understand the structure, dimensions, variables and statistical characteristics of both datasets. The inspection also identifies missing observations and duplicate records that may affect the reliability of subsequent analysis.

```python
# Inspect the application dataset
print("APPLICATION DATASET INFORMATION")

apps.info()

print("\nApplication Dataset Description:")
display(apps.describe(include='all'))

print("\nMissing Values in Application Dataset:")
print(apps.isnull().sum())

print("\nDuplicate Records in Application Dataset:")
print(apps.duplicated().sum())


# Inspect the user reviews dataset
print("\nUSER REVIEWS DATASET INFORMATION")

reviews.info()

print("\nMissing Values in Reviews Dataset:")
print(reviews.isnull().sum())

print("\nDuplicate Records in Reviews Dataset:")
print(reviews.duplicated().sum())
```

# 3. Data Cleaning and Preprocessing

Data cleaning is an essential stage because real-world datasets frequently contain missing observations, duplicate entries, inconsistent formats and incorrect data types. In the Google Play Store dataset, the installation and price variables are initially stored as strings. Application sizes also contain different units, including megabytes and kilobytes.

The preprocessing stage converts these variables into numerical formats, handles invalid records, removes duplicate entries and standardises application size. The original datasets are preserved separately so that the cleaned data can be compared with the original records.

```python
# Preserve original datasets
apps_raw = apps.copy()
reviews_raw = reviews.copy()

# Create working copies
df = apps.copy()
rev = reviews.copy()

# Remove unnecessary spaces from column names
df.columns = df.columns.str.strip()
rev.columns = rev.columns.str.strip()

# Remove malformed application record
df = df[df['Category'].astype(str) != '1.9'].copy()

# Remove duplicate records
df = df.drop_duplicates()

# Convert Rating into numeric format
df['Rating'] = pd.to_numeric(
    df['Rating'],
    errors='coerce'
)

# Convert Reviews into numeric format
df['Reviews'] = pd.to_numeric(
    df['Reviews'],
    errors='coerce'
)

# Clean and convert Installs
df['Installs'] = (
    df['Installs']
    .astype(str)
    .str.replace(',', '', regex=False)
    .str.replace('+', '', regex=False)
)

df['Installs'] = pd.to_numeric(
    df['Installs'],
    errors='coerce'
)

# Clean and convert Price
df['Price'] = (
    df['Price']
    .astype(str)
    .str.replace('$', '', regex=False)
)

df['Price'] = pd.to_numeric(
    df['Price'],
    errors='coerce'
)

# Convert application size into MB
def convert_size(size):

    size = str(size)

    if size == 'nan' or size == 'Varies with device':
        return np.nan

    elif size.endswith('M'):
        return float(size.replace('M', ''))

    elif size.endswith('k'):
        return float(size.replace('k', '')) / 1024

    else:
        return np.nan

df['Size'] = df['Size'].apply(convert_size)

# Convert Last Updated into datetime
df['Last Updated'] = pd.to_datetime(
    df['Last Updated'],
    errors='coerce'
)

# Remove records without essential application details
df = df.dropna(
    subset=['App', 'Category']
)

print("Cleaned Application Dataset Shape:", df.shape)

display(df.head())
```

## Missing Value Analysis

Missing observations are examined after the initial cleaning process. The analysis identifies the number of unavailable values in each column. Missing ratings are retained as missing rather than being automatically replaced with arbitrary values, allowing rating calculations to use only valid observations.

```python
print("Missing Values After Cleaning")
print(df.isnull().sum())

print("\nMissing Values in Reviews Dataset")
print(rev.isnull().sum())
```

## Before and After Cleaning Comparison

The following code produces a comparison of the original and cleaned application datasets. It examines row counts, null values, duplicate records and data types to demonstrate the effect of preprocessing.

```python
before_summary = pd.DataFrame({
    'Measure': [
        'Total Rows',
        'Total Columns',
        'Missing Values',
        'Duplicate Records'
    ],
    'Before Cleaning': [
        apps_raw.shape[0],
        apps_raw.shape[1],
        apps_raw.isnull().sum().sum(),
        apps_raw.duplicated().sum()
    ]
})

after_summary = pd.DataFrame({
    'Measure': [
        'Total Rows',
        'Total Columns',
        'Missing Values',
        'Duplicate Records'
    ],
    'After Cleaning': [
        df.shape[0],
        df.shape[1],
        df.isnull().sum().sum(),
        df.duplicated().sum()
    ]
})

cleaning_comparison = before_summary.merge(
    after_summary,
    on='Measure'
)

display(cleaning_comparison)
```

## Save the Cleaned Dataset

The cleaned application dataset is exported as a new CSV file so that it can be reused without repeating the entire preprocessing procedure.

```python
df.to_csv(
    'Cleaned_Google_Play_Store.csv',
    index=False
)

print("Cleaned dataset saved successfully.")

files.download('Cleaned_Google_Play_Store.csv')
```

# 4. Category Analysis

Category analysis examines the distribution of applications across different Google Play Store categories. The number of applications in each category provides an indication of the level of competition and market saturation. Categories containing a large number of applications may represent highly competitive segments, whereas categories with fewer applications may have comparatively lower representation.

A bar chart is used to compare the number of applications across categories and identify the most represented segments of the application market.

```python
# Count applications in each category
category_count = df['Category'].value_counts()

print("Applications Across Categories:")
print(category_count)

# Visualise category distribution
plt.figure(figsize=(14, 7))

category_count.plot(
    kind='bar'
)

plt.title(
    'Distribution of Applications Across Categories'
)

plt.xlabel('Application Category')
plt.ylabel('Number of Applications')

plt.xticks(rotation=90)
plt.tight_layout()
plt.show()
```

# 5. Ratings Analysis

Ratings analysis explores the distribution of application ratings and examines the average rating received by applications in different categories. Ratings are important indicators of user satisfaction and provide information about the perceived quality of applications.

The rating distribution is visualised through a histogram, while category-wise average ratings are compared using a bar chart. Missing ratings are excluded from the calculations.

## Distribution of Application Ratings

```python
plt.figure(figsize=(9, 5))

sns.histplot(
    df['Rating'].dropna(),
    bins=20,
    kde=True
)

plt.title(
    'Distribution of Google Play Store App Ratings'
)

plt.xlabel('Application Rating')
plt.ylabel('Number of Applications')

plt.show()
```

## Average Rating by Category

```python
average_rating = (
    df.groupby('Category')['Rating']
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(14, 7))

average_rating.plot(
    kind='bar'
)

plt.title('Average Application Rating by Category')

plt.xlabel('Application Category')
plt.ylabel('Average Rating')

plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

print("Average Rating by Category:")
display(average_rating)
```

# 6. Application Size and Installation Analysis

This section examines the relationship between application size and the number of installations. Application size can influence downloading decisions, particularly when users have limited device storage or internet connectivity. Installation figures provide an indication of application reach and popularity.

A scatter plot is used to visualise the relationship between application size and installations. Since installation counts vary substantially, a logarithmic scale is applied to make the distribution easier to examine. A correlation matrix is also generated to explore the association between numerical variables.

## Relationship Between App Size and Installs

```python
plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x='Size',
    y='Installs',
    alpha=0.5
)

plt.title(
    'Relationship Between Application Size and Installs'
)

plt.xlabel('Application Size (MB)')
plt.ylabel('Number of Installs')

plt.yscale('log')

plt.show()
```

## Correlation Analysis

```python
numeric_data = df[
    ['Rating', 'Reviews', 'Size', 'Installs', 'Price']
]

correlation_matrix = numeric_data.corr()

plt.figure(figsize=(9, 6))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title('Correlation Between Application Variables')

plt.show()
```

# 7. Pricing Analysis

Pricing analysis investigates the distribution of free and paid applications available on the Google Play Store. The comparison provides an understanding of the pricing structure of the application market and the relative prevalence of free applications.

The paid application subset is further examined to understand the distribution of application prices. The analysis helps identify whether paid applications are concentrated within a particular price range.

## Free and Paid Application Distribution

```python
type_count = df['Type'].value_counts()

plt.figure(figsize=(7, 5))

type_count.plot(
    kind='pie',
    autopct='%1.1f%%'
)

plt.title(
    'Distribution of Free and Paid Applications'
)

plt.ylabel('')

plt.show()

print(type_count)
```

## Price Distribution of Paid Applications

```python
paid_apps = df[
    df['Type'] == 'Paid'
].copy()

plt.figure(figsize=(9, 5))

sns.histplot(
    paid_apps['Price'].dropna(),
    bins=30,
    kde=True
)

plt.title('Price Distribution of Paid Applications')

plt.xlabel('Application Price ($)')
plt.ylabel('Number of Applications')

if not paid_apps['Price'].dropna().empty:
    plt.xlim(
        0,
        paid_apps['Price'].quantile(0.95)
    )

plt.show()
```

# 8. Estimated Revenue Analysis by Category

Revenue analysis provides an approximate comparison of the potential installation-based value of paid applications across categories. The calculation multiplies the listed application price by the recorded installation count.

This measure should be interpreted as an estimated gross value based on the available dataset rather than actual developer revenue. It does not account for refunds, platform commissions, taxes, subscriptions, promotional pricing or the exact number of paid purchases.

```python
# Calculate estimated value for paid applications
paid_apps['Estimated Revenue'] = (
    paid_apps['Price'] * paid_apps['Installs']
)

# Calculate estimated value by category
revenue_category = (
    paid_apps.groupby('Category')['Estimated Revenue']
    .sum()
    .sort_values(ascending=False)
)

plt.figure(figsize=(14, 7))

revenue_category.plot(
    kind='bar'
)

plt.title('Estimated Revenue by Application Category')

plt.xlabel('Application Category')
plt.ylabel('Estimated Revenue ($)')

plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

print("Top Categories by Estimated Revenue:")

display(
    revenue_category.head(10)
)
```

# 9. User Review Sentiment Analysis

Sentiment analysis is used to understand the opinions and attitudes expressed by users in application reviews. The review dataset contains written feedback and sentiment-related information. The project uses TextBlob to calculate polarity scores from translated review text and classify reviews as positive, negative or neutral.

Sentiment polarity ranges from -1 to +1. Negative values indicate negative sentiment, positive values indicate positive sentiment, and values close to zero indicate neutral sentiment. This approach provides a rule-based sentiment classification rather than a trained machine learning classifier.

## Review Data Preprocessing

```python
# Create a working copy of the review dataset
rev = reviews.copy()

# Remove missing review text
rev = rev.dropna(
    subset=['Translated_Review']
)

# Convert review text into string format
rev['Translated_Review'] = (
    rev['Translated_Review'].astype(str)
)

# Remove empty review text
rev = rev[
    rev['Translated_Review'].str.strip() != ''
]

display(rev.head())
```

## Install and Import TextBlob

```python
!pip install textblob
```

```python
from textblob import TextBlob
```

## Calculate Sentiment Polarity

```python
# Calculate polarity for each review
rev['Calculated_Polarity'] = (
    rev['Translated_Review']
    .apply(lambda text: TextBlob(text).sentiment.polarity)
)

# Classify sentiment
def classify_sentiment(polarity):

    if polarity > 0:
        return 'Positive'

    elif polarity < 0:
        return 'Negative'

    else:
        return 'Neutral'

rev['Calculated_Sentiment'] = (
    rev['Calculated_Polarity']
    .apply(classify_sentiment)
)

display(
    rev[
        [
            'App',
            'Translated_Review',
            'Calculated_Polarity',
            'Calculated_Sentiment'
        ]
    ].head()
)
```

## Sentiment Distribution

The sentiment distribution compares the number of positive, negative and neutral reviews. This visualisation provides an overview of the general tone of user feedback across the applications represented in the dataset.

```python
sentiment_count = (
    rev['Calculated_Sentiment']
    .value_counts()
)

plt.figure(figsize=(8, 5))

sns.barplot(
    x=sentiment_count.index,
    y=sentiment_count.values
)

plt.title('Distribution of User Review Sentiments')

plt.xlabel('Sentiment')
plt.ylabel('Number of Reviews')

plt.show()

print(sentiment_count)
```

## Sentiment Polarity Distribution

```python
plt.figure(figsize=(9, 5))

sns.histplot(
    rev['Calculated_Polarity'],
    bins=30,
    kde=True
)

plt.title('Distribution of Review Sentiment Polarity')

plt.xlabel('Sentiment Polarity')
plt.ylabel('Number of Reviews')

plt.show()
```

# 10. Sentiment Analysis by Application Category

The category-wise sentiment analysis connects user reviews with the application dataset through the application name. This makes it possible to compare the sentiment of users across different application categories.

A stacked bar chart is generated to show the distribution of positive, neutral and negative reviews within each category. The results help identify categories receiving comparatively favourable or unfavourable user feedback.

```python
# Merge review records with application categories
merged_data = pd.merge(
    rev,
    df[['App', 'Category']],
    on='App',
    how='inner'
)

# Create category-wise sentiment table
sentiment_category = pd.crosstab(
    merged_data['Category'],
    merged_data['Calculated_Sentiment']
)

# Display sentiment table
display(sentiment_category)

# Visualise sentiment across categories
sentiment_category.plot(
    kind='bar',
    stacked=True,
    figsize=(15, 7)
)

plt.title(
    'User Sentiment Across Application Categories'
)

plt.xlabel('Application Category')
plt.ylabel('Number of Reviews')

plt.xticks(rotation=90)

plt.legend(
    title='Sentiment'
)

plt.tight_layout()
plt.show()
```

# 11. Top 10 Most Installed Applications

This section identifies the ten most installed applications in the dataset. The analysis provides an overview of applications with the highest recorded installation figures and helps understand which applications have achieved substantial reach within the Google Play Store ecosystem.

```python
top_apps = (
    df[
        ['App', 'Category', 'Installs']
    ]
    .dropna(subset=['Installs'])
    .sort_values(
        'Installs',
        ascending=False
    )
    .drop_duplicates(subset='App')
    .head(10)
)

plt.figure(figsize=(12, 6))

sns.barplot(
    data=top_apps,
    x='Installs',
    y='App'
)

plt.title('Top 10 Most Installed Applications')

plt.xlabel('Number of Installs')
plt.ylabel('Application Name')

plt.show()

display(top_apps)
```

# 12. Interactive Visualisation Using Plotly

Plotly is used to create an interactive visualisation of application categories and installation counts. Interactive charts allow users to explore the data by hovering over individual observations and examining the associated values.

```python
!pip install plotly
```

```python
import plotly.express as px

# Prepare category-level data
plotly_data = (
    df.groupby('Category')
    .agg(
        Total_Apps=('App', 'nunique'),
        Average_Rating=('Rating', 'mean'),
        Total_Installs=('Installs', 'sum')
    )
    .reset_index()
)

# Create interactive scatter plot
fig = px.scatter(
    plotly_data,
    x='Total_Apps',
    y='Average_Rating',
    size='Total_Installs',
    color='Category',
    hover_name='Category',
    title='Interactive Analysis of App Categories',
    labels={
        'Total_Apps': 'Number of Applications',
        'Average_Rating': 'Average Rating'
    }
)

fig.show()
```

# 13. Final Project Summary

The final summary consolidates the major analytical measures obtained from the cleaned application and review datasets. It displays the total number of unique applications, the number of processed reviews, the average application rating, the distribution of free and paid applications and the sentiment classification of user reviews.

```python
print("FINAL PROJECT SUMMARY")

print(
    "\nTotal Applications Analysed:",
    df['App'].nunique()
)

print(
    "\nTotal Reviews Analysed:",
    len(rev)
)

print(
    "\nAverage Application Rating:",
    round(df['Rating'].mean(), 2)
)

print(
    "\nFree and Paid Applications:"
)

print(
    df['Type'].value_counts()
)

print(
    "\nReview Sentiment Summary:"
)

print(
    rev['Calculated_Sentiment'].value_counts()
)

print(
    "\nTop Five Application Categories:"
)

print(
    df['Category'].value_counts().head(5)
)

print(
    "\nTop Five Categories by Average Rating:"
)

print(
    average_rating.head(5)
)

print(
    "\nTop Five Categories by Estimated Revenue:"
)

print(
    revenue_category.head(5)
)
```

# 14. Key Findings and Interpretation

The analysis of application categories helps identify the most represented segments of the Google Play Store and provides an indication of market competition. The rating analysis reveals differences in average user ratings across categories and helps assess how users evaluate applications. The relationship between application size and installations provides an understanding of whether application storage requirements are associated with installation patterns.

The pricing analysis distinguishes between free and paid applications and examines the distribution of listed prices among paid applications. The estimated revenue calculation provides a comparative measure of potential installation-based value across categories, although it should not be treated as actual revenue earned by developers.

The sentiment analysis evaluates the written feedback submitted by users and classifies reviews into positive, negative and neutral categories. The category-wise sentiment comparison helps identify differences in user feedback across application segments. Together, these findings provide a broad understanding of application-market structure, user preferences and customer feedback.

# 15. Conclusion

The Google Play Store analysis demonstrates how data analytics can be applied to understand the Android application market using real-world datasets. The project combines data cleaning, exploratory data analysis, statistical summaries, graphical visualisation and sentiment analysis to examine different aspects of application performance and user behaviour.

The analysis provides three important areas of insight for developers planning to launch a new application. The first is market competition, which can be examined through the distribution of applications across categories and the identification of highly represented segments. The second is application performance, which can be explored through ratings, installations, application size and pricing patterns. The third is customer satisfaction, which can be understood through sentiment analysis of written user reviews.

The findings can support developers in evaluating market opportunities, understanding user expectations, examining competitive categories and improving application design and pricing decisions. The project also demonstrates the practical use of Python libraries in transforming raw data into meaningful analytical insights.

The final conclusions should be updated with the actual categories, ratings and sentiment results generated by executing the notebook.

# 16. Project Limitations

The analysis is based on the records available in the supplied Google Play Store datasets and may not represent the complete or current application market. Installation figures are recorded in ranges in the original dataset, so they should not be interpreted as exact download counts. The estimated revenue measure is based on listed prices and recorded installations and does not represent actual developer earnings.

TextBlob provides a rule-based sentiment classification method and may not fully recognise sarcasm, context, slang or complex expressions. The category-wise sentiment results also depend on the availability and quality of matching application names across the two datasets. These limitations should be considered when interpreting the findings.

# 17. Repository Structure

```text
Google-Play-Store-Analysis/
│
├── googleplaystore.csv
│
├── googleplaystore_user_reviews.csv
│
├── Cleaned_Google_Play_Store.csv
│
├── Google_Play_Store_Analysis.ipynb
│
├── README.md
│
├── Screenshots/
│
└── Charts_and_Graphs/
```

# 18. Learning Outcomes

This project provides practical experience in loading and processing multiple datasets, identifying data-quality problems, converting inconsistent variables into appropriate formats, performing exploratory data analysis and creating meaningful visualisations using Python. It also develops an understanding of sentiment analysis, category-level comparisons, application pricing patterns and the interpretation of analytical results.

The project demonstrates how data analytics can be used to explore a digital marketplace and transform application information and customer feedback into insights that may support business and product-development decisions.

---

**Project:** Unveiling the Android App Market – Google Play Store Analysis

**Internship:** OASIS INFOBYTE Data Analytics Internship

**Level:** Level 2

**Task:** Task 4

**Tools:** Python, Pandas, NumPy, Matplotlib, Seaborn, TextBlob, Plotly and Google Colab
