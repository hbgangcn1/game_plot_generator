import jieba.posseg as pseg
import os
import pathlib
import plotly.express as px
import streamlit as st
import re
import warnings
from collections import Counter
from dotenv import load_dotenv
from openai import OpenAI

# 获取当前文件所在目录
base_dir = pathlib.Path(__file__).parent.resolve()

# 修改文件加载路径, 加载停用词和情感词
stopwords_files = {
    "中文": base_dir / "stopwords_zh.txt",
    "English": base_dir / "stopwords_en.txt"
}

positive_words_files = {
    "中文": base_dir / "positive_words_zh.txt",
    "English": base_dir / "positive_words_en.txt"
}

negative_words_files = {
    "中文": base_dir / "negative_words_zh.txt",
    "English": base_dir / "negative_words_en.txt"
}

# 设置页面
st.set_page_config(
    page_title="游戏剧情生成器",
    page_icon="🎮",
    layout="centered",
    initial_sidebar_state="expanded"
)

warnings.filterwarnings("ignore", message="pkg_resources is deprecated")


# 安全获取API密钥的函数
def get_api_key():
    # 先尝试从环境变量获取
    if "DEEPSEEK_API_KEY" in os.environ:
        return os.environ["DEEPSEEK_API_KEY"]

    # 再尝试从Streamlit secrets获取
    try:
        return st.secrets["DEEPSEEK_API_KEY"]
    except (KeyError, AttributeError, TypeError):
        # KeyError: 密钥不存在
        # AttributeError: st.secrets 不可用
        # TypeError: 错误的类型访问
        pass

    # 最后尝试从本地secrets.toml获取（仅用于开发）
    try:
        load_dotenv()
        return os.getenv("DEEPSEEK_API_KEY")
    except (OSError, ImportError):
        # OSError: 文件操作错误
        # ImportError: dotenv 导入问题
        return None


# 使用安全方式获取API密钥
api_key = get_api_key()
if api_key:
    client = OpenAI(
        api_key=api_key,
        base_url="https://api.deepseek.com"
    )
else:
    client = None

# 初始化session_state
if 'generated_plot' not in st.session_state:
    st.session_state.generated_plot = None
if 'world_type' not in st.session_state:
    st.session_state.world_type = ""
if 'streaming_content' not in st.session_state:
    st.session_state.streaming_content = ""
if 'language' not in st.session_state:
    st.session_state.language = "中文"
if 'analysis_container' not in st.session_state:
    st.session_state.analysis_container = None
if 'world_select' not in st.session_state:
    st.session_state.world_select = "奇幻"  # 默认值
if 'char_input' not in st.session_state:
    st.session_state.char_input = ""  # 文本区域内容
if 'current_character' not in st.session_state:
    st.session_state.current_character = ""  # 用于存储当前生成剧情的角色描述

# 应用自定义样式
st.markdown("""
<style>
    .typewriter {
        background-color: #f8f9fa;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #dee2e6;
        margin-bottom: 20px;
        font-size: 16px;
        line-height: 1.6;
        white-space: pre-wrap;
        max-height: 400px;
        overflow-y: auto;
    }
    .cursor {
        display: inline-block;
        width: 8px;
        height: 16px;
        background-color: #333;
        margin-left: 4px;
        animation: blink 1s infinite;
        vertical-align: middle;
    }
    @keyframes blink {
        0% { opacity: 1; }
        50% { opacity: 0; }
        100% { opacity: 1; }
    }
    .spinner {
        display: inline-block;
        margin-right: 10px;
        animation: spin 1s linear infinite;
    }
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    .stDownloadButton>button {
        width: 100%;
        background-color: #4f46e5;
        color: white;
        border: none;
        padding: 10px 24px;
        border-radius: 8px;
        font-weight: bold;
        cursor: pointer;
        transition: background-color 0.3s;
    }
    .stDownloadButton>button:hover {
        background-color: #4338ca;
    }
    .stFormSubmitButton>button {
        width: 100%;
        background-color: #4f46e5;
        color: white;
        border: none;
        padding: 10px 24px;
        border-radius: 8px;
        font-weight: bold;
        cursor: pointer;
        transition: background-color 0.3s;
    }
    .stFormSubmitButton>button:hover {
        background-color: #4338ca;
    }
</style>
""", unsafe_allow_html=True)


# 加载词列表的函数
def load_word_list(file_path):
    """从文本文件加载词列表"""
    words = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                word = line.strip()
                if word:  # 跳过空行
                    words.append(word)
    except FileNotFoundError:
        st.warning(f"词列表文件未找到: {file_path}")
    return words


# 加载所有词列表（在应用启动时加载一次）
if 'word_lists' not in st.session_state:
    st.session_state.word_lists = {}
    for lang in ["中文", "English"]:
        # 将Path对象转换为字符串路径
        stop_path = str(stopwords_files[lang])
        pos_path = str(positive_words_files[lang])
        neg_path = str(negative_words_files[lang])

        st.session_state.word_lists[lang] = {
            "stopwords": load_word_list(stop_path),
            "positive_words": load_word_list(pos_path),
            "negative_words": load_word_list(neg_path)
        }


# 语言切换回调函数
def change_language():
    new_language = st.session_state.lang_radio_ui

    # 清除文本区域内容
    st.session_state.char_input = ""

    # 清除生成的内容
    st.session_state.generated_plot = None
    st.session_state.streaming_content = ""
    st.session_state.analysis_container = None
    st.session_state.current_character = ""

    # 设置世界观默认值
    if new_language == "中文":
        st.session_state.world_select = "奇幻"
    else:
        st.session_state.world_select = "Fantasy"

    # 更新语言状态
    st.session_state.language = new_language


with st.container():
    col1, col2 = st.columns([5, 1])
    with col1:
        title_text = (
            "游戏剧情生成器" if st.session_state.language == "中文"
            else "Game Plot Generator"
        )
        st.markdown(
            f"<h1 style='font-size: 24px; margin-bottom: 0;'>🎮 "
            f"{title_text}</h1>",
            unsafe_allow_html=True
        )

    with col2:
        lang_label = (
            "语言" if st.session_state.language == "中文"
            else "Language"
        )
        lang_index = (
            0 if st.session_state.language == "中文"
            else 1
        )
        st.radio(
            lang_label,
            ["中文", "English"],
            horizontal=True,
            index=lang_index,
            key="lang_radio_ui",
            on_change=change_language,
            label_visibility="collapsed"
        )

# 页面说明
with st.container():
    description = (
        "使用AI生成您专属的游戏剧情！选择世界观，描述主角特征，"
        "一键生成300字的精彩剧情。"
        if st.session_state.language == "中文"
        else "Generate your own game plots with AI! Select a world view, "
        "describe the protagonist, and create 300-word stories with one click."
    )
    st.markdown(
        f"""
        <div style="background-color: rgba(241, 245, 249, 0.7);
            padding: 15px; border-radius: 10px; margin-bottom: 20px;
            margin-top: 10px;">
            {description}
        </div>
        """,
        unsafe_allow_html=True
    )

# 创建表单
with st.form(key='plot_generator'):
    world_label = (
        "选择游戏世界观" if st.session_state.language == "中文"
        else "Select Game Worldview"
    )

    # 根据语言设置选项
    if st.session_state.language == "中文":
        world_options = ["奇幻", "赛博朋克", "武侠"]
    else:
        world_options = ["Fantasy", "Cyberpunk", "Wuxia"]

    # 使用 session_state 中的值
    world_index = 0
    if st.session_state.world_select in world_options:
        world_index = world_options.index(st.session_state.world_select)
    world_type = st.selectbox(
        world_label,
        world_options,
        index=world_index,
        key="world_select"
    )

    char_label = (
        "描述主角特征" if st.session_state.language == "中文"
        else "Describe the protagonist"
    )
    char_placeholder = (
        "例如：一位失去记忆的精灵弓箭手，右眼有神秘符文..."
        if st.session_state.language == "中文"
        else "e.g., An elven archer with amnesia, "
        "a mysterious rune in the right eye..."
    )
    character = st.text_area(
        char_label,
        value=st.session_state.char_input,
        placeholder=char_placeholder,
        height=100,
        key="char_input"
    )

    btn_label = (
        "生成剧情" if st.session_state.language == "中文"
        else "Generate Plot"
    )
    generate_btn = st.form_submit_button(
        btn_label,
        use_container_width=True
    )

# 创建剧情显示容器
text_container = st.empty()

# 处理生成请求
if generate_btn:
    # 清除之前的剧情和分析内容
    st.session_state.generated_plot = None
    st.session_state.streaming_content = ""
    st.session_state.analysis_container = None
    st.session_state.current_character = character  # 保存当前生成使用的角色描述

    if not client:
        error_msg = (
            "API客户端未初始化！请检查.env文件中的API密钥"
            if st.session_state.language == "中文"
            else "API client not initialized! "
            "Please check API key in .env file"
        )
        st.error(error_msg)
        st.stop()

    if not character.strip():
        warning_msg = (
            "请输入主角特征！"
            if st.session_state.language == "中文"
            else "Please describe the protagonist!"
        )
        st.warning(warning_msg)
        st.stop()

    # 保存到不会冲突的状态变量
    st.session_state.world_type = world_type
    st.session_state.streaming_content = ""

    loading_text = (
        "正在生成剧情，请稍候..."
        if st.session_state.language == "中文"
        else "Generating plot, please wait..."
    )
    text_container.markdown(
        f'<div class="typewriter">'
        f'<div class="spinner">⏳</div> {loading_text}'
        '<span class="cursor"></span>'
        '</div>',
        unsafe_allow_html=True
    )

    try:
        if st.session_state.language == "English":
            prompt = (
                "You are a professional game writer, "
                "create a plot in English with:\n"
                f"1. Worldview: {world_type}\n"
                f"2. Protagonist: {character}\n"
                "3. Must include: moral dilemma & combat scene\n"
                "4. Strict length: 300 words\n\n"
                "Output:"
            )
            system_content = (
                "You are an experienced game plot designer, "
                "skilled in creating game plots for various worldviews."
            )
        else:
            prompt = (
                "你是一位资深游戏编剧，用中文创作剧情：\n"
                f"1. 世界观：{world_type}\n"
                f"2. 主角：{character}\n"
                "3. 必须包含：道德困境和战斗场景\n"
                "4. 严格限制300字\n\n"
                "输出："
            )
            system_content = (
                "你是一位经验丰富的游戏剧情设计师，"
                "擅长创作各种世界观的游戏剧情。"
            )

        stream = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": system_content},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=800,
            stream=True
        )

        full_response = ""
        for chunk in stream:
            if chunk.choices[0].delta.content:
                content_chunk = chunk.choices[0].delta.content
                full_response += content_chunk
                st.session_state.streaming_content = full_response

                text_container.markdown(
                    '<div class="typewriter">'
                    f'{st.session_state.streaming_content}'
                    '<span class="cursor"></span>'
                    '</div>',
                    unsafe_allow_html=True
                )

        st.session_state.generated_plot = full_response
        st.session_state.streaming_content = full_response

        text_container.markdown(
            '<div class="typewriter">'
            f'{st.session_state.streaming_content}'
            '</div>',
            unsafe_allow_html=True
        )

    except Exception as e:
        error_prefix = (
            "生成剧情时出错:"
            if st.session_state.language == '中文'
            else 'Error generating plot:'
        )
        st.error(f"{error_prefix} {str(e)}")
        st.session_state.generated_plot = None

# 显示生成的剧情
elif st.session_state.generated_plot:
    text_container.markdown(
        '<div class="typewriter">'
        f'{st.session_state.generated_plot}'
        '</div>',
        unsafe_allow_html=True
    )

# 显示剧情标题和下载按钮
if st.session_state.get("generated_plot"):
    plot_title = (
        f"**{st.session_state.world_type}世界剧情**"
        if st.session_state.language == "中文"
        else f"**{st.session_state.world_type} World Plot**"
    )
    st.subheader(plot_title)

    char_label = (
        "主角设定" if st.session_state.language == '中文'
        else 'Protagonist'
    )
    st.markdown(
        f"**{char_label}**: "
        f"{st.session_state.current_character}"  # 使用保存的当前角色描述
    )
    st.divider()

    world_label = (
        "世界观" if st.session_state.language == '中文'
        else 'Worldview'
    )
    char_label = (
        "主角" if st.session_state.language == '中文'
        else 'Protagonist'
    )
    plot_label = (
        "剧情" if st.session_state.language == '中文'
        else 'Plot'
    )

    plot_text = (
        f"{world_label}: {st.session_state.world_type}\n\n"
        f"{char_label}: {st.session_state.current_character}\n\n"
        f"{plot_label}:\n{st.session_state.generated_plot}"
    )

    btn_label = (
        "下载剧情" if st.session_state.language == "中文"
        else "Download Plot"
    )
    file_name = (
        f"{st.session_state.world_type}_剧情.txt"
        if st.session_state.language == "中文"
        else f"{st.session_state.world_type}_plot.txt"
    )

    st.download_button(
        label=btn_label,
        data=plot_text,
        file_name=file_name,
        mime="text/plain",
        use_container_width=True
    )

    analysis_title = (
        "📊 剧情智能分析"
        if st.session_state.language == "中文"
        else "📊 Plot Analysis"
    )
    st.subheader(analysis_title)

    # 创建分析内容容器
    st.session_state.analysis_container = st.container()

# 在分析容器中显示分析内容
analysis_condition = (
    st.session_state.get("generated_plot") and
    st.session_state.get("analysis_container")
)
if analysis_condition:
    with st.session_state.analysis_container:
        # 获取当前语言的词列表
        current_lang = st.session_state.language
        word_lists = st.session_state.word_lists.get(current_lang, {})

        stopwords = word_lists.get("stopwords", [])
        positive_words = word_lists.get("positive_words", [])
        negative_words = word_lists.get("negative_words", [])

        def enhanced_text_analysis(
                text, language, stopwords,
                positive_words, negative_words):
            if language == "中文":
                words = pseg.cut(text)
                words = [
                    word for word, flag in words
                    if len(word) > 1 and word not in stopwords
                ]
            else:
                # 使用正则表达式进行简单分词
                words = re.findall(r'\b\w+\b', text.lower())

                # 过滤停用词和短词
                words = [
                    word for word in words
                    if len(word) > 2 and word not in stopwords
                ]

            word_freq = Counter(words).most_common(15)
            sentiment_score = (
                sum(1 for w in words if w in positive_words) -
                sum(1 for w in words if w in negative_words)
            )
            return words, word_freq, sentiment_score

        words, word_freq, sentiment_score = enhanced_text_analysis(
            st.session_state.generated_plot,
            st.session_state.language,
            stopwords,
            positive_words,
            negative_words
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            sentiment_label = (
                "情感倾向"
                if st.session_state.language == "中文"
                else "Sentiment"
            )
            if st.session_state.language == "中文":
                sentiment_value = "积极" if sentiment_score > 0 else "消极"
            else:
                if sentiment_score > 0:
                    sentiment_value = "Positive"
                else:
                    sentiment_value = "Negative"

            st.metric(
                sentiment_label,
                sentiment_value,
                delta=sentiment_score
            )
        with col2:
            metric_label = (
                "关键词数量"
                if st.session_state.language == "中文"
                else "Unique Keywords"
            )
            st.metric(metric_label, len(set(words)))
        with col3:
            metric_label = (
                "总词数"
                if st.session_state.language == "中文"
                else "Total Words"
            )
            st.metric(metric_label, len(words))

        if word_freq:
            x_label = (
                '关键词'
                if st.session_state.language == "中文"
                else 'Keywords'
            )
            y_label = (
                '出现次数'
                if st.session_state.language == "中文"
                else 'Frequency'
            )
            title = (
                "高频词分析"
                if st.session_state.language == "中文"
                else "Keyword Frequency Analysis"
            )

            fig = px.bar(
                x=[w[0] for w in word_freq],
                y=[w[1] for w in word_freq],
                labels={'x': x_label, 'y': y_label},
                title=title,
                color=[w[1] for w in word_freq],
                color_continuous_scale='Bluered'
            )
            fig.update_layout(
                xaxis_tickangle=-45,
                yaxis_title=y_label,
                xaxis_title=x_label,
                title_font_size=16
            )
            st.plotly_chart(fig)

            cloud_title = (
                "关键词云"
                if st.session_state.language == "中文"
                else "Keyword Cloud"
            )
            st.write(f"**{cloud_title}**")

            min_freq = min(count for _, count in word_freq)
            max_freq = max(count for _, count in word_freq)

            keywords_html = []
            for word, count in word_freq:
                # 动态计算字体大小
                if max_freq > min_freq:
                    ratio = (count - min_freq) / (max_freq - min_freq)
                    font_size = 12 + ratio * 24
                else:
                    font_size = 24

                # 根据情感着色
                if word in positive_words:
                    color = "#4CBB17"
                elif word in negative_words:
                    color = "#E34234"
                else:
                    color = "#4299e1"

                span_html = (
                    f'<span style="font-size:{font_size}px; margin:5px; '
                    f'color:{color};">{word}</span>'
                )
                keywords_html.append(span_html)

            container_style = (
                "text-align: center; padding: 20px; "
                "border: 1px solid #e0e0e0; border-radius: 10px;"
            )
            st.markdown(
                f'<div style="{container_style}">'
                f'{" ".join(keywords_html)}</div>',
                unsafe_allow_html=True
            )
        else:
            warning_msg = (
                "未提取到有效关键词"
                if st.session_state.language == "中文"
                else "No valid keywords extracted"
            )
            st.warning(warning_msg)

# 侧边栏说明
with st.sidebar:
    sidebar_title = (
        "📖 使用说明"
        if st.session_state.language == "中文"
        else "📖 Instructions"
    )
    st.header(sidebar_title)

    if st.session_state.language == "中文":
        instructions = """
        1. <b>选择世界观</b> - 从下拉菜单中选择奇幻、赛博朋克或武侠<br>
        2. <b>描述主角</b> - 详细描述主角的特征、背景或特殊能力<br>
        3. <b>生成剧情</b> - 点击按钮创建300字左右的游戏剧情<br>
        4. <b>保存结果</b> - 生成后可下载剧情文本<br><br>
        *注意：生成通常需要10-20秒时间*
        """
    else:
        instructions = (
            "1. <b>Select Worldview</b> - Choose from Fantasy, Cyberpunk "
            "or Wuxia<br>"
            "2. <b>Describe Protagonist</b> - Detail the protagonist's "
            "features, background or abilities<br>"
            "3. <b>Generate Plot</b> - Click to create a 300-word game "
            "story<br>"
            "4. <b>Save Result</b> - Download the generated plot<br><br>"
            "*Note: Generation usually takes 10-20 seconds*"
        )

    st.markdown(
        f"""
        <div style="background-color: rgba(241, 245, 249, 0.7);
            padding: 15px; border-radius: 10px; margin-bottom: 15px;
            color: #333;">
            {instructions}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()
    footer_text = (
        "由DeepSeek API提供支持 | 使用Streamlit构建"
        if st.session_state.language == "中文"
        else "Powered by DeepSeek API | Built with Streamlit"
    )
    st.caption(footer_text)
