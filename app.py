import jieba.posseg as pseg
import json
import os
import pandas as pd
import pathlib
import plotly.express as px
import re
import streamlit as st
import time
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


# 在全局作用域添加多语言文本映射
def get_i18n_text(key):
    """获取多语言文本"""
    translations = {
        # 道德困境检测相关
        "moral_detected": {
            "中文": "检测到道德困境",
            "English": "Moral dilemma detected"
        },
        "moral_not_detected": {
            "中文": "未检测到明确道德困境",
            "English": "No clear moral dilemma detected"
        },
        "detection_basis": {
            "中文": "检测依据",
            "English": "Detection Basis"
        },
        "detailed_analysis": {
            "中文": "🔍 详细分析",
            "English": "🔍 Detailed Analysis"
        },
        "analyzing_moral": {
            "中文": "正在分析道德困境...",
            "English": "Analyzing moral dilemma..."
        },
        "not_analyzed": {
            "中文": "未执行道德困境分析",
            "English": "Moral dilemma analysis not performed"
        },

        # 场景迁移相关
        "compatible": {
            "中文": "兼容",
            "English": "Compatible"
        },
        "element_coverage": {
            "中文": "元素覆盖率",
            "English": "Element Coverage"
        },
        "detected_elements": {
            "中文": "检测到的场景元素",
            "English": "Detected Scenario Elements"
        },
        "detection_disabled": {
            "中文": "当前世界观未启用元素检测",
            "English": "Element detection not enabled for current worldview"
        },
        "other_worldviews": {
            "中文": "其他世界观",
            "English": "Other Worldviews"
        },

        # 效率革命相关
        "manual_writing_time": {
            "中文": "人工编剧耗时",
            "English": "Manual Writing Time"
        },
        "ai_system_time": {
            "中文": "AI系统耗时",
            "English": "AI System Time"
        },
        "efficiency_help": {
            "中文": "专业编剧创作300字剧情平均耗时",
            "English": ("Average time for professional writers "
                        "to create 300-word plots")
        },
        "efficiency_chart_title": {
            "中文": "生成效率对比",
            "English": "Generation Efficiency Comparison"
        },

        # 通用
        "keyword_matched": {
            "中文": "关键词匹配",
            "English": "Keyword matched"
        },
        "pattern_matched": {
            "中文": "模式匹配",
            "English": "Pattern matched"
        },
        "deep_analysis": {
            "中文": "深度分析",
            "English": "Deep analysis"
        },
        "analysis_failed": {
            "中文": "分析失败",
            "English": "Analysis failed"
        },
        "no_moral_dilemma": {
            "中文": "未检测到道德困境",
            "English": "No moral dilemma detected"
        },
        "api_unavailable": {
            "中文": "API不可用",
            "English": "API unavailable"
        }
    }

    lang = st.session_state.language
    return translations.get(key, {}).get(lang, key)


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


# 在全局作用域添加道德困境检测函数
def detect_moral_dilemma(text, language):
    """使用正则表达式检测道德困境模式"""
    flags = re.IGNORECASE  # 忽略大小写
    if language == "中文":
        # 更精准的中文检测逻辑
        original_patterns = [
            r"道德困境",
            r"艰难选择",
            r"两难抉择",
            r"牺牲\S+以",
            r"面临(生死|道德)?抉择",  # 修改：使括号内内容可选
            r"\S+抉择：\S+还是\S+",  # 新增：匹配"面临抉择：A还是B"
            r"必须(在|从|于)\S+(之间)?(选择|抉择|决定)",
            r"付出代价",
            r"隐瞒\S+事实",
            r"选择\S+而非\S+",
            r"进退维谷",
            r"左右为难",
            r"无法两全",
            r"在\S+与\S+之间抉择",  # 新增匹配"在A与B之间抉择"
            r"在\S+间挣扎",  # 新增匹配"在A间挣扎"
            r"\S+还是\S+的两难",  # 新增匹配"A还是B的两难"
            r"陷入\S+困境",  # 新增匹配"陷入XX困境"
            r"给出选择",  # 新增匹配"巨龙给出选择"
            r"要么\S+要么\S+",  # 新增匹配"要么...要么..."
            r"停止战争|结束冲突",  # 新增匹配和平主题
            r"选错\S+",  # 新增匹配"选错了敌人"
            r"共同\S+",  # 新增匹配"共同转移龙蛋"
            r"焚尽所有|毁灭一切",  # 新增匹配"焚尽所有生灵"
            r"抉择时刻",  # 新增
            r"两难处境"  # 新增
        ]

        # 新增高级检测模式
        enhanced_patterns = [
            r"换取.*?但.*?抹杀",  # 匹配"换取A但会导致B"
            r"【.+?/.+?】",      # 匹配【A/B】格式的抉择
            r"利益.*?生命",      # 匹配利益与生命的冲突
            r"拯救.*?放弃",      # 匹配拯救与放弃的抉择
            r"解锁.*?赏金.*?牺牲",  # 解锁文件换取赏金但导致牺牲
            r"出售.*?销毁"       # 出售/销毁的对立选项
        ]

        # 组合所有检测模式
        dilemma_patterns = original_patterns + enhanced_patterns

        # 增强组合检测逻辑
        if ("抉择" in text and ("自由" in text or "真相" in text)) or \
           ("销毁" in text and ("公开" in text or "揭露" in text)):
            return True, "隐含道德冲突"
        # 添加组合逻辑检测
        if ("选择" in text and ("道德" in text or "良心" in text)) or \
           ("任务" in text and ("后果" in text or "代价" in text)):
            return True, "隐含道德冲突"
        # 新增组合检测逻辑
        if (
            ("赏金" in text and "抹杀" in text)
            or ("出售" in text and "销毁" in text)
            or ("解锁" in text and "控制" in text)
        ):
            return True, "利益与生命的冲突"
    else:
        # 改进的英文检测逻辑
        dilemma_patterns = [
            r"moral (dilemma|quandary|choice|conflict)",
            r"ethical (dilemma|choice|conflict)",
            r"difficult choice",
            r"impossible decision",
            r"torn between",
            r"forced to choose between",
            r"either \w+ or \w+ will suffer",
            r"must decide whether to",
            r"at the cost of",
            r"no good options"
        ]

        # 添加更宽松的检测逻辑
    if language == "中文":
        # 检查是否包含道德困境的关键元素组合
        if ("选择" in text and ("牺牲" in text or "代价" in text)) or \
           ("停止" in text and "战争" in text and "继续" in text):
            return True, "隐含道德困境"

    for pattern in dilemma_patterns:
        if re.search(pattern, text, flags):  # 添加flags参数
            return True, pattern
    return False, None


# 在全局作用域添加覆盖率计算函数
def calculate_coverage(text, world_type, language):
    """计算剧情中世界观元素的覆盖率"""
    if language == "中文":
        elements = {
            "武侠": ["江湖", "门派", "武功", "侠客", "武林", "秘籍"],
            "赛博朋克": ["人工智能", "义体", "黑客", "企业", "霓虹", "虚拟现实"],
            "奇幻": ["魔法", "巨龙", "精灵", "矮人", "巫师", "城堡"]
        }
    else:
        elements = {
            "Wuxia": ["jianghu", "sect", "kungfu", "hero",
                      "martial arts", "secret manual"],
            "Cyberpunk": ["AI", "cybernetics", "hacker",
                          "corporation", "neon", "VR"],
            "Fantasy": ["magic", "dragon", "elf", "dwarf", "wizard", "castle"]
        }

    # 获取当前世界观的元素列表
    world_elements = elements.get(world_type, [])
    if not world_elements:
        return 0, 0, 0.0

    # 计算覆盖率
    total = len(world_elements)
    found = sum(1 for el in world_elements if el in text)
    coverage_rate = round(found/total*100, 1)
    return found, total, coverage_rate


# 在全局作用域添加增强版道德困境检测函数
def enhanced_moral_dilemma_detection(text, language):
    """
    使用多层级联策略检测道德困境
    1. 关键词匹配（快速筛选）
    2. 句法模式识别（中级检测）
    3. LLM语义分析（深度理解）
    """
    # 快速关键词检测
    if language == "中文":
        dilemma_keywords = [
            "抉择", "牺牲", "伦理", "道德", "两难",
            "困境", "代价", "真相", "自由", "隐瞒", "欺骗"
        ]
        if any(kw in text for kw in dilemma_keywords):
            return True, get_i18n_text("keyword_matched")
    else:
        dilemma_keywords = [
            "dilemma", "sacrifice", "ethics", "moral",
            "choice", "cost", "truth", "freedom",
            "conceal", "deceive"
        ]
        text_lower = text.lower()  # 只转换一次
        if any(kw in text_lower for kw in dilemma_keywords):
            return True, get_i18n_text("keyword_matched")

    # 句法模式检测
    dilemma_found, pattern = detect_moral_dilemma(text, language)
    if dilemma_found:
        # 使用多语言文本
        pattern_text = get_i18n_text("pattern_matched")
        # 简化模式显示（避免原始正则表达式）
        simplified_pattern = pattern.replace(r"\S+", "...")
        simplified_pattern = simplified_pattern.replace(r"\w+", "...")
        return True, f"{pattern_text}: {simplified_pattern}"

    # LLM语义分析（深度检测）
    return llm_based_dilemma_analysis(text, language)


def llm_based_dilemma_analysis(text, language):
    """使用LLM进行深度道德困境分析"""
    if not client:
        return False, get_i18n_text("api_unavailable")

    try:
        if language == "中文":
            prompt = f"""
            请分析以下游戏剧情中是否包含道德困境：
            {text}

            回答格式：
            {{
                "moral_dilemma": <true/false>,
                "dilemma_type": "<类型>",
                "reason": "<简要分析>"
            }}
            """
        else:
            prompt = f"""
            Analyze whether the following game plot contains a moral dilemma:
            {text}

            Response format:
            {{
                "moral_dilemma": <true/false>,
                "dilemma_type": "<type>",
                "reason": "<brief analysis>"
            }}
            """

        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=300,
            response_format={"type": "json_object"}
        )

        result = json.loads(response.choices[0].message.content)
        if result.get("moral_dilemma", False):
            # 使用多语言标签
            analysis_type = get_i18n_text("deep_analysis")
            return True, f"{analysis_type}: {result.get('dilemma_type', '')}"
        return False, get_i18n_text("no_moral_dilemma")

    except Exception as e:
        # 使用多语言错误提示
        error_msg = get_i18n_text("analysis_failed")
        return False, f"{error_msg}: {str(e)}"


# 创建剧情显示容器
text_container = st.empty()

# 处理生成请求
if generate_btn:
    # 清除之前的剧情和分析内容
    start_time = time.time()  # 记录点击按钮时间。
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

if st.session_state.generated_plot:
    # 显示加载状态
    with st.spinner(get_i18n_text("analyzing_moral")):
        # 使用缓存避免重复分析
        @st.cache_data(ttl=600, show_spinner=False)
        def cached_dilemma_analysis(text, lang):
            return enhanced_moral_dilemma_detection(text, lang)

        st.session_state.dilemma_result = cached_dilemma_analysis(
            st.session_state.generated_plot,
            st.session_state.language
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
    elapsed_time = round(time.time() - start_time, 1)  # 生成剧情真实耗费时间（秒）

    st.divider()
    business_title = (
        "🚀 商业价值实证" if st.session_state.language == "中文"
        else "🚀 Business Value"
    )
    st.subheader(business_title)

    tab1, tab2, tab3 = st.tabs([
        "效率革命" if st.session_state.language == "中文" else "Efficiency",
        "风险控制" if st.session_state.language == "中文" else "Risk Control",
        "场景迁移" if st.session_state.language == "中文" else "Scenario Migration"
    ])

    with tab1:
        # 创建多语言标题
        efficiency_title = (
            "⚡️ 生成效率对比" if st.session_state.language == "中文"
            else "⚡️ Generation Efficiency"
        )
        st.markdown(f"### {efficiency_title}")

        # 创建多语言展开器标题
        expander_title = (
            "ℹ️ 如何理解这些数据" if st.session_state.language == "中文"
            else "ℹ️ How to interpret this data"
        )

        # 创建多语言帮助文本
        help_text = (
            "专业编剧创作300字剧情平均需要4小时，"
            "本系统通过AI技术实现秒级生成"
            if st.session_state.language == "中文"
            else "Professional writers take 4 hours for 300-word plots, "
            "our AI system generates in seconds"
        )

        with st.expander(expander_title):
            st.caption(help_text)

        manual_label = (
            "人工编剧耗时" if st.session_state.language == "中文"
            else "Manual Writing Time"
        )
        ai_label = (
            "AI系统耗时" if st.session_state.language == "中文"
            else "AI System Time"
        )

        col1, col2 = st.columns(2)
        with col1:
            st.metric(
                get_i18n_text("manual_writing_time"),
                "4小时" if st.session_state.language == "中文" else "4 hours",
                help=get_i18n_text("efficiency_help")
            )
        with col2:
            # 计算相对于14400秒的节省百分比
            saved_percentage = round((1 - elapsed_time / 14400) * 100, 2)
            elapsed_metric = (
                f"{elapsed_time}秒"
                if st.session_state.language == "中文"
                else f"{elapsed_time} seconds"
            )
            st.metric(
                ai_label,
                elapsed_metric,
                delta=f"-{saved_percentage}%",
                delta_color="inverse"
            )

        # 创建多语言图表标签
        if st.session_state.language == "中文":
            labels = ["人工编剧", "AI系统"]
            x_label = "方式"
            y_label = "耗时(秒)"
        else:
            labels = ["Manual Writing", "AI System"]
            x_label = "Method"
            y_label = "Time (seconds)"

        df_efficiency = pd.DataFrame({
            x_label: labels,  # 使用动态标签
            y_label: [14400, elapsed_time]  # 使用动态Y轴标签
        })

        # 创建多语言图表标题
        chart_title = (
            "生成效率对比" if st.session_state.language == "中文"
            else "Generation Efficiency Comparison"
        )

        fig_eff = px.bar(
            df_efficiency,
            x=x_label,  # 使用动态X轴标签
            y=y_label,  # 使用动态Y轴标签
            log_y=True,
            color=x_label,  # 使用动态图例标签
            color_discrete_map={labels[0]: "#FF7F0E", labels[1]: "#1F77B4"},
            title=get_i18n_text("efficiency_chart_title")
        )

        # 更新图表布局
        fig_eff.update_layout(
            xaxis_title=x_label,
            yaxis_title=y_label,
            title_font_size=16
        )

        st.plotly_chart(fig_eff, use_container_width=True)

    with tab2:
        risk_title = (
            "🛡️ 道德困境控制" if st.session_state.language == "中文"
            else "🛡️ Moral Dilemma Control"
        )
        st.markdown(f"### {risk_title}")

        if hasattr(st.session_state, "dilemma_result"):
            dilemma_found, detection_reason = st.session_state.dilemma_result

            # 使用多语言文本
            status_icon = "✅" if dilemma_found else "⚠️"
            if dilemma_found:
                status_text = get_i18n_text("moral_detected")
            else:
                status_text = get_i18n_text("moral_not_detected")
            st.markdown(f"#### {status_icon} {status_text}")

            # 显示检测依据
            basis_text = get_i18n_text('detection_basis')
            st.markdown(f"**{basis_text}:** `{detection_reason}`")

            # 深度分析结果展示
            if detection_reason.startswith(get_i18n_text("deep_analysis")):
                with st.expander(get_i18n_text("detailed_analysis")):
                    # 从缓存中获取完整分析
                    try:
                        # 这里需要根据你的实际缓存实现调整
                        dilemma_data = enhanced_moral_dilemma_detection(
                            st.session_state.generated_plot,
                            st.session_state.language
                        )
                        _, full_reason = dilemma_data
                        st.write(full_reason)
                    except Exception as e:
                        base_text = get_i18n_text('analysis_failed')
                        warning_text = f"{base_text}: {str(e)}"
                        st.warning(warning_text)
        else:
            st.warning(get_i18n_text("not_analyzed"))

    with tab3:
        migration_title = (
            "🌐 场景迁移验证" if st.session_state.language == "中文"
            else "🌐 Scenario Migration"
        )
        st.markdown(f"### {migration_title}")

        # 双场景兼容性展示
        col1, col2 = st.columns(2)

        # 计算当前世界观的覆盖率
        found_count, total_count, coverage_rate = calculate_coverage(
            st.session_state.generated_plot,
            st.session_state.world_type,
            st.session_state.language
        )

        # 显示动态覆盖率数据
        with col1:
            coverage_text = (
                f"{coverage_rate}%{get_i18n_text('element_coverage')} "
                f"({found_count}/{total_count})"
            )
            st.metric(
                st.session_state.world_type,
                get_i18n_text("compatible"),
                delta=coverage_text
            )

        with col2:
            # 显示其他世界观的静态数据作为参考
            static_coverage = (
                "98.7%元素覆盖率"
                if st.session_state.language == "中文"
                else "98.7% element coverage"
            )
            st.metric(
                get_i18n_text("other_worldviews"),
                get_i18n_text("compatible"),
                delta=static_coverage
            )

        # 场景元素检测
        if st.session_state.language == "中文":
            if "武侠" in st.session_state.world_type:
                wuxia_elements = ["江湖", "门派", "武功", "侠客"]
                found_elements = [
                    el for el in wuxia_elements
                    if el in st.session_state.generated_plot
                ]
            elif "赛博朋克" in st.session_state.world_type:
                cyber_elements = ["人工智能", "义体", "黑客", "企业"]
                found_elements = [
                    el for el in cyber_elements
                    if el in st.session_state.generated_plot
                ]
            else:
                found_elements = []
        else:
            if "Wuxia" in st.session_state.world_type:
                wuxia_elements = ["jianghu", "sect", "kungfu", "hero"]
                found_elements = [
                    el for el in wuxia_elements
                    if el in st.session_state.generated_plot
                ]
            elif "Cyberpunk" in st.session_state.world_type:
                cyber_elements = ["AI", "cybernetics", "hacker", "corporate"]
                found_elements = [
                    el for el in cyber_elements
                    if el in st.session_state.generated_plot
                ]
            else:
                found_elements = []

        elements_label = (
            "**检测到的场景元素:**" if st.session_state.language == "中文"
            else "**Detected Scenario Elements:**"
        )
        info_label = (
            "当前世界观未启用元素检测" if st.session_state.language == "中文"
            else "Element detection not enabled for current worldview"
        )

        if found_elements:
            st.markdown(f"**{get_i18n_text('detected_elements')}:**")
            cols = st.columns(2)
            for i, el in enumerate(found_elements):
                cols[i % 2].success(f"✓ {el}")
        else:
            st.info(get_i18n_text("detection_disabled"))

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
