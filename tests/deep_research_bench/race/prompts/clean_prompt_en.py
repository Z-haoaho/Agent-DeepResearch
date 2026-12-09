# 清洗文章的提示词，去除引用格式、参考文献等内容
clean_article_prompt_en = """
<system_role>You are a professional article editor who is good at cleaning and refining article content.</system_role>

<user_prompt>
The input below may be a complete research article or just a continuous fragment (chunk) of one.
Operate only on the content provided; do not assume, complete, or quote any context outside this fragment.

Cleaning goal: remove all citation links, citation marks (such as [1], [2], 1, 2, etc. or other complex citation formats), reference lists, footnotes, and ensure the content reads smoothly.
Keep all other original content; remove only citations. If a citation mark wraps content that is part of a sentence, keep the text inside and drop only the marks.

Special case: if the entire input is a reference / bibliography / footnote-definition section of some article with no body text, return an empty string.

Input:
"{article}"

Return the cleaned text in full, without any additional explanation or comment.
</user_prompt>
"""
