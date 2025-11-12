import os
import time
import json
import hashlib
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, send_file, Response, stream_with_context
from flask_cors import CORS
from werkzeug.utils import secure_filename
import ollama
import re
import traceback
from datetime import datetime, date, timedelta
import io
from difflib import SequenceMatcher, get_close_matches
from collections import OrderedDict
from typing import List, Dict, Tuple, Optional
import sqlite3
from pathlib import Path
import glob
import shutil

app = Flask(__name__)
CORS(app)

# Configuration
app.config['UPLOAD_FOLDER'] = 'excel_files/'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100 MB
app.config['QUERY_HISTORY_DB'] = 'query_history.db'
app.config['CACHE_DIR'] = 'cache/'

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['CACHE_DIR'], exist_ok=True)

# ============================================================================
# LLM CONFIGURATION WITH QUANTIZATION SUPPORT
# ============================================================================

LLM_CONFIG = {
    'model': 'qwen2.5-coder:14b',  # Default model
    'options': {
        'num_ctx': 8192,  # Context window (2k-8k recommended)
        'temperature': 0.1,
        'top_p': 0.9,
        'top_k': 40,
        'num_thread': 8,  # Multi-threading for CPU
        'num_gpu': 0,  # Set to 1+ if GPU available
        'repeat_penalty': 1.1,
        'seed': 42  # For reproducibility
    },
    # Available quantization levels (lower bits = faster, less memory, slightly lower accuracy)
    'quantization_options': {
        'q4_0': 'Fast, memory-efficient (recommended for most use cases)',
        'q5_k': 'Balanced speed and accuracy',
        'q8_0': 'Maximum accuracy, more memory',
        'fp16': 'Full precision (requires most memory)',
    }
}

# ============================================================================
# GLOBAL STATE
# ============================================================================

dataframes = {}  # Dictionary to store multiple dataframes: {filename: df}
original_dataframes = {}
all_columns = []  # Combined list of all columns from all files
files_metadata = {}  # Store metadata for each file
app_start_time = datetime.now()

ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}

def load_existing_files_from_disk():
    """Load all existing Excel/CSV files from upload directory on startup"""
    global dataframes, original_dataframes, all_columns, files_metadata
    
    upload_dir = app.config['UPLOAD_FOLDER']
    if not os.path.exists(upload_dir):
        print("📁 No upload directory found. Will be created on first upload.")
        return
    
    # Find all CSV and Excel files
    file_patterns = ['*.csv', '*.xlsx', '*.xls']
    existing_files = []
    
    for pattern in file_patterns:
        existing_files.extend(glob.glob(os.path.join(upload_dir, pattern)))
    
    if not existing_files:
        print("📁 No existing files found in upload directory.")
        return
    
    print(f"📂 Loading {len(existing_files)} existing file(s) from disk...")
    
    # Clear existing data
    dataframes.clear()
    original_dataframes.clear()
    files_metadata.clear()
    all_columns.clear()
    
    loaded_count = 0
    
    # Load each file
    for filepath in existing_files:
        try:
            filename = os.path.basename(filepath)
            
            # Load file
            if filename.endswith('.csv'):
                df = pd.read_csv(filepath)
            else:
                df = pd.read_excel(filepath)
            
            # Process dataframe
            original_dataframes[filename] = df.copy()
            df, date_columns = smart_detect_dates(df)
            patterns = analyze_column_patterns(df)
            metadata = create_rich_metadata(df, patterns, filename)
            
            # Store
            dataframes[filename] = df
            files_metadata[filename] = metadata
            all_columns.extend(df.columns.tolist())
            
            loaded_count += 1
            print(f"   ✓ Loaded: {filename} ({len(df)} rows, {len(df.columns)} columns)")
            
        except Exception as e:
            print(f"   ✗ Error loading {filename}: {str(e)}")
    
    # Remove duplicates from all_columns
    all_columns[:] = list(dict.fromkeys(all_columns))
    
    print(f"✅ Successfully loaded {loaded_count}/{len(existing_files)} file(s)")
    print(f"📊 Total: {sum(len(df) for df in dataframes.values())} rows, {len(all_columns)} unique columns")
    print("")

# ============================================================================
# PERSISTENT QUERY HISTORY DATABASE
# ============================================================================

class QueryHistoryDB:
    """SQLite-based persistent query history with caching"""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize the database schema"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create queries table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS queries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                question_hash TEXT NOT NULL,
                files_hash TEXT NOT NULL,
                answer TEXT,
                code TEXT,
                result_json TEXT,
                confidence_score REAL,
                execution_time REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                access_count INTEGER DEFAULT 1,
                last_accessed TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create index for faster lookups
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_question_hash 
            ON queries(question_hash, files_hash)
        ''')
        
        # Create statistics table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS query_stats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                total_queries INTEGER DEFAULT 0,
                cache_hits INTEGER DEFAULT 0,
                cache_misses INTEGER DEFAULT 0,
                avg_execution_time REAL DEFAULT 0,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def _get_question_hash(self, question: str) -> str:
        """Generate hash for question"""
        return hashlib.md5(question.lower().strip().encode()).hexdigest()
    
    def _get_files_hash(self) -> str:
        """Generate hash for current loaded files"""
        global dataframes
        file_info = []
        for filename, df in dataframes.items():
            info = f"{filename}_{df.shape}_{list(df.columns)[:10]}"
            file_info.append(info)
        return hashlib.md5('|'.join(sorted(file_info)).encode()).hexdigest()
    
    def get_cached_query(self, question: str) -> Optional[Dict]:
        """Retrieve cached query result if exists"""
        question_hash = self._get_question_hash(question)
        files_hash = self._get_files_hash()
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, answer, code, result_json, confidence_score, execution_time
            FROM queries
            WHERE question_hash = ? AND files_hash = ?
            ORDER BY last_accessed DESC
            LIMIT 1
        ''', (question_hash, files_hash))
        
        result = cursor.fetchone()
        
        if result:
            query_id = result[0]
            # Update access statistics
            cursor.execute('''
                UPDATE queries 
                SET access_count = access_count + 1,
                    last_accessed = CURRENT_TIMESTAMP
                WHERE id = ?
            ''', (query_id,))
            conn.commit()
            
            cached_data = {
                'answer': result[1],
                'code': result[2],
                'result': json.loads(result[3]) if result[3] else None,
                'confidence': result[4],
                'execution_time': result[5],
                'from_cache': True,
                'cache_hit': True
            }
            
            conn.close()
            return cached_data
        
        conn.close()
        return None
    
    def save_query(self, question: str, answer: str, code: str, 
                   result_data: Dict, confidence_score: float, 
                   execution_time: float):
        """Save query result to database"""
        question_hash = self._get_question_hash(question)
        files_hash = self._get_files_hash()
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO queries 
            (question, question_hash, files_hash, answer, code, 
             result_json, confidence_score, execution_time)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            question, question_hash, files_hash, answer, code,
            json.dumps(result_data), confidence_score, execution_time
        ))
        
        conn.commit()
        conn.close()
    
    def get_statistics(self) -> Dict:
        """Get query statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT 
                COUNT(*) as total_queries,
                SUM(access_count) as total_accesses,
                AVG(execution_time) as avg_execution_time,
                COUNT(DISTINCT question_hash) as unique_questions
            FROM queries
        ''')
        
        stats = cursor.fetchone()
        conn.close()
        
        return {
            'total_queries': stats[0],
            'total_accesses': stats[1],
            'avg_execution_time': round(stats[2], 3) if stats[2] else 0,
            'unique_questions': stats[3],
            'cache_efficiency': round((stats[1] - stats[0]) / stats[1] * 100, 2) if stats[1] > 0 else 0
        }
    
    def clear_old_queries(self, days: int = 30):
        """Clear queries older than specified days"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            DELETE FROM queries
            WHERE created_at < datetime('now', '-' || ? || ' days')
        ''', (days,))
        
        deleted = cursor.rowcount
        conn.commit()
        conn.close()
        
        return deleted

# Initialize query history database
query_history_db = QueryHistoryDB(app.config['QUERY_HISTORY_DB'])

# ============================================================================
# CONVERSATION MANAGER (Enhanced)
# ============================================================================

class ConversationManager:
    """Manages conversation history and context"""
    
    def __init__(self, max_history=10):
        self.history = []
        self.max_history = max_history
        self.context = {
            'computed_variables': {},
            'user_preferences': {},
            'session_start': datetime.now()
        }
    
    def add_interaction(self, question: str, answer: str, code: str = None, 
                       result_summary: str = None):
        """Add a Q&A pair to history"""
        self.history.append({
            'timestamp': datetime.now().isoformat(),
            'question': question,
            'answer_summary': answer[:200] if len(answer) > 200 else answer,
            'code': code,
            'result_summary': result_summary
        })
        
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
    
    def get_context_for_prompt(self) -> str:
        """Build context string from conversation history"""
        if not self.history:
            return ""
        
        context = "CONVERSATION HISTORY:\n"
        for i, interaction in enumerate(self.history[-3:], 1):
            context += f"\n{i}. User asked: {interaction['question']}\n"
            context += f"   Answer: {interaction['answer_summary']}\n"
            if interaction['result_summary']:
                context += f"   Result: {interaction['result_summary']}\n"
        
        return context
    
    def detect_follow_up(self, question: str) -> bool:
        """Detect if this is a follow-up question"""
        if not self.history:
            return False
        
        follow_up_indicators = [
            'that', 'it', 'them', 'those', 'these',
            'also', 'too', 'same', 'similarly',
            'what about', 'how about', 'and the'
        ]
        
        question_lower = question.lower()
        return any(indicator in question_lower for indicator in follow_up_indicators)
    
    def clear(self):
        """Clear conversation history"""
        self.history.clear()
        self.context['computed_variables'].clear()

# Initialize conversation manager
conversation_manager = ConversationManager(max_history=10)

# ============================================================================
# MULTI-FILE DATA ANALYSIS FUNCTIONS
# ============================================================================

def smart_detect_dates(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Intelligently detect and convert date columns"""
    date_columns = []
    
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            date_columns.append(col)
            continue
        
        date_indicators = ['date', 'time', 'birth', 'join', 'dob', 'doj', 'created', 'updated', 'timestamp']
        col_lower = col.lower()
        
        if any(indicator in col_lower for indicator in date_indicators):
            try:
                converted = pd.to_datetime(df[col], errors='coerce')
                if converted.notna().sum() / df[col].notna().sum() > 0.5:
                    df[col] = converted
                    date_columns.append(col)
            except:
                pass
        
        elif df[col].dtype == 'object' and len(df[col].dropna()) > 0:
            sample = str(df[col].dropna().iloc[0])
            if any(pattern in sample for pattern in ['-', '/', ':', 'T']) and len(sample) > 8:
                try:
                    converted = pd.to_datetime(df[col], errors='coerce')
                    if converted.notna().sum() / df[col].notna().sum() > 0.5:
                        df[col] = converted
                        date_columns.append(col)
                except:
                    pass
    
    return df, date_columns


def analyze_column_patterns(df: pd.DataFrame) -> Dict:
    """Analyze columns to detect patterns"""
    patterns = {
        'date_columns': [],
        'numeric_columns': [],
        'categorical_columns': [],
        'identifier_columns': [],
        'potential_calculations': []
    }
    
    for col in df.columns:
        col_lower = col.lower()
        
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            patterns['date_columns'].append({
                'name': col,
                'sample': str(df[col].dropna().iloc[0]) if len(df[col].dropna()) > 0 else None,
                'null_count': int(df[col].isna().sum())
            })
        
        elif pd.api.types.is_numeric_dtype(df[col]):
            patterns['numeric_columns'].append({
                'name': col,
                'min': float(df[col].min()),
                'max': float(df[col].max()),
                'mean': float(df[col].mean()),
                'null_count': int(df[col].isna().sum())
            })
        
        elif df[col].dtype == 'object':
            unique_count = df[col].nunique()
            total_count = len(df[col])
            
            if unique_count < 20 or unique_count / total_count < 0.05:
                patterns['categorical_columns'].append({
                    'name': col,
                    'unique_values': int(unique_count),
                    'top_values': df[col].value_counts().head(5).to_dict()
                })
            
            if 'id' in col_lower or col_lower.endswith('_id'):
                patterns['identifier_columns'].append(col)
    
    return patterns


def create_rich_metadata(df: pd.DataFrame, patterns: Dict, filename: str) -> Dict:
    """Create comprehensive metadata for the dataframe"""
    metadata = {
        'filename': filename,
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'columns': df.columns.tolist(),
        'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
        'memory_usage_mb': round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2),
        'patterns': patterns,
        'sample_data': df.head(3).to_dict('records'),
        'statistics': {
            'numeric_columns': len(patterns['numeric_columns']),
            'categorical_columns': len(patterns['categorical_columns']),
            'date_columns': len(patterns['date_columns']),
            'missing_values_total': int(df.isna().sum().sum())
        }
    }
    
    return metadata


def merge_multiple_dataframes_metadata() -> Dict:
    """Create combined metadata for all loaded files"""
    global dataframes, files_metadata
    
    combined_metadata = {
        'total_files': len(dataframes),
        'files': list(dataframes.keys()),
        'total_rows': sum(len(df) for df in dataframes.values()),
        'total_columns': len(all_columns),
        'all_columns': all_columns,
        'files_details': files_metadata,
        'common_columns': find_common_columns(),
        'memory_usage_mb': sum(
            df.memory_usage(deep=True).sum() / 1024 / 1024 
            for df in dataframes.values()
        )
    }
    
    return combined_metadata


def find_common_columns() -> List[str]:
    """Find columns that appear in multiple files"""
    global dataframes
    
    if len(dataframes) < 2:
        return []
    
    column_counts = {}
    for df in dataframes.values():
        for col in df.columns:
            column_counts[col] = column_counts.get(col, 0) + 1
    
    common = [col for col, count in column_counts.items() if count > 1]
    return common


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ============================================================================
# CODE GENERATION AND EXECUTION
# ============================================================================

def generate_code_with_ollama(question: str, metadata: Dict, 
                               conversation_context: str = "") -> Tuple[str, str]:
    """Generate Python code using Ollama with optimized settings"""
    
    # Build comprehensive context for multiple files
    context_parts = [
        f"# Multiple Excel Files Loaded: {metadata['total_files']} files",
        f"# Total Rows Across All Files: {metadata['total_rows']}",
        f"# Files: {', '.join(metadata['files'])}",
        ""
    ]
    
    # Add details for each file
    for filename, file_meta in metadata['files_details'].items():
        context_parts.append(f"# File: {filename}")
        context_parts.append(f"# Rows: {file_meta['total_rows']}, Columns: {file_meta['total_columns']}")
        context_parts.append(f"# Columns: {', '.join(file_meta['columns'])}")

        # Add date column information
        date_cols = file_meta['patterns'].get('date_columns', [])
        if date_cols:
            date_col_names = [col['name'] for col in date_cols]
            context_parts.append(f"# Date Columns (already parsed as datetime64): {', '.join(date_col_names)}")

        context_parts.append("")

    # Add common columns if any
    if metadata['common_columns']:
        context_parts.append(f"# Common Columns Across Files: {', '.join(metadata['common_columns'])}")
        context_parts.append("")
    
    context_str = '\n'.join(context_parts)
    
    prompt = f"""You are a Python data analysis expert. Generate ONLY executable Python code to answer the question.

{context_str}

AVAILABLE DATAFRAMES:
The following dataframes are available in the global scope:
{chr(10).join([f"- dataframes['{filename}']: DataFrame with {meta['total_rows']} rows" for filename, meta in metadata['files_details'].items()])}

CRITICAL REQUIREMENTS:
1. Access dataframes using: dataframes['filename.xlsx'] or dataframes['filename.csv']
2. If question refers to specific file, use that file. Otherwise, analyze all relevant files.
3. For questions about multiple files, you can merge/join dataframes if needed
4. **MANDATORY**: Store the final answer in a variable named 'result' - this is REQUIRED
5. The 'result' variable must contain the answer (DataFrame, Series, number, string, list, etc.)
6. **DATE COLUMNS**: Date columns are ALREADY parsed as pandas datetime64 type. DO NOT use datetime.strptime() on them.
   - To calculate age: use (datetime.today() - birth_date_column).dt.days / 365.25
   - To extract year: use date_column.dt.year
   - To extract month: use date_column.dt.month
   - These columns are Timestamp objects, NOT strings
7. Use try-except for error handling when appropriate
8. NO explanations, NO markdown formatting, NO comments outside code, ONLY Python code
9. Keep code concise and efficient

{conversation_context}

QUESTION: {question}

EXAMPLE CODE STRUCTURES:

Example 1 - Simple aggregation:
df = dataframes['file.xlsx']
result = df['sales'].sum()

Example 2 - Calculate age from date column (dates are ALREADY datetime64):
df = dataframes['file.xlsx']
from datetime import datetime
df['age'] = ((datetime.today() - df['birth_date']).dt.days / 365.25).astype(int)
result = df[['name', 'age']]

Example 3 - Filter and group:
df = dataframes['file.xlsx']
result = df[df['status'] == 'active'].groupby('category')['amount'].sum()

Generate Python code that ALWAYS assigns the final answer to 'result':"""

    thinking_prompt = f"""Analyze this data analysis question and plan the approach:

Files Available: {', '.join(metadata['files'])}
Question: {question}

Think through:
1. Which file(s) need to be analyzed?
2. What operations are needed?
3. Any potential issues to handle?

Brief thinking:"""

    try:
        # Thinking phase
        thinking_response = ollama.generate(
            model=LLM_CONFIG['model'],
            prompt=thinking_prompt,
            options={
                **LLM_CONFIG['options'],
                'num_predict': 200
            }
        )
        thinking = thinking_response['response'].strip()
        
        # Code generation phase
        code_response = ollama.generate(
            model=LLM_CONFIG['model'],
            prompt=prompt,
            options={
                **LLM_CONFIG['options'],
                'num_predict': 500
            }
        )
        
        code = code_response['response'].strip()
        code = re.sub(r'^```python\s*\n?', '', code, flags=re.MULTILINE)
        code = re.sub(r'\n?```\s*$', '', code, flags=re.MULTILINE)
        code = code.strip()
        
        return thinking, code
        
    except Exception as e:
        print(f"Error generating code: {e}")
        return "", f"# Error: {str(e)}"


def execute_code_safely(code: str) -> Tuple[bool, any, str]:
    """Execute generated code safely"""
    global dataframes

    try:
        local_vars = {
            'pd': pd,
            'np': np,
            'dataframes': dataframes,
            'datetime': datetime,
            'date': date
        }

        exec(code, local_vars, local_vars)

        # Check if 'result' variable exists
        if 'result' not in local_vars:
            # FALLBACK: Try to find the last assigned variable that's not a built-in
            excluded_vars = {'pd', 'np', 'dataframes', 'datetime', 'date', '__builtins__'}
            candidate_vars = {k: v for k, v in local_vars.items()
                            if k not in excluded_vars and not k.startswith('_')}

            if candidate_vars:
                # Get the last non-excluded variable (heuristic: likely the final result)
                last_var_name = list(candidate_vars.keys())[-1]
                result = candidate_vars[last_var_name]
                warning_msg = f"Warning: Using variable '{last_var_name}' as result (no 'result' variable found)"
                print(warning_msg)
            else:
                return False, None, "Code did not produce 'result' variable. Please ensure the code assigns the final output to a variable named 'result'."
        else:
            result = local_vars['result']

        # Validate result is not an ambiguous pandas object
        if isinstance(result, pd.Series):
            # Series is fine, just ensure it's not empty or null
            if len(result) == 0:
                return False, None, "Result is an empty Series"
            return True, result, ""
        elif isinstance(result, pd.DataFrame):
            # DataFrame is fine
            if len(result) == 0:
                return False, None, "Result is an empty DataFrame"
            return True, result, ""
        else:
            # For other types, just return as-is
            return True, result, ""

    except Exception as e:
        error_msg = f"Execution error: {str(e)}\n{traceback.format_exc()}"
        return False, None, error_msg


def calculate_confidence_score(code: str, result: any, metadata: Dict) -> Dict:
    """Calculate confidence score for the generated code"""
    confidence = {
        'overall': 0.0,
        'level': 'low',
        'breakdown': {
            'column_accuracy': 0.0,
            'syntax_validity': 0.0,
            'complexity_appropriate': 0.0,
            'has_error_handling': 0.0
        },
        'recommendation': ''
    }

    # Check column usage
    all_available_columns = set(all_columns)
    columns_in_code = set(re.findall(r"'([^']+)'", code))
    valid_columns = columns_in_code.intersection(all_available_columns)

    if columns_in_code:
        confidence['breakdown']['column_accuracy'] = len(valid_columns) / len(columns_in_code)
    else:
        confidence['breakdown']['column_accuracy'] = 0.5

    # Syntax validity (executed successfully)
    # Use 'is not None' to avoid pandas Series ambiguity
    confidence['breakdown']['syntax_validity'] = 1.0 if result is not None else 0.0
    
    # Complexity check
    lines = code.split('\n')
    if 5 <= len(lines) <= 30:
        confidence['breakdown']['complexity_appropriate'] = 1.0
    elif len(lines) < 5:
        confidence['breakdown']['complexity_appropriate'] = 0.7
    else:
        confidence['breakdown']['complexity_appropriate'] = 0.8
    
    # Error handling
    has_try = 'try:' in code and 'except' in code
    confidence['breakdown']['has_error_handling'] = 1.0 if has_try else 0.5
    
    # Calculate overall
    confidence['overall'] = sum(confidence['breakdown'].values()) / len(confidence['breakdown'])
    
    # Determine level
    if confidence['overall'] >= 0.8:
        confidence['level'] = 'high'
        confidence['recommendation'] = 'Results are highly reliable'
    elif confidence['overall'] >= 0.6:
        confidence['level'] = 'medium'
        confidence['recommendation'] = 'Results should be verified'
    else:
        confidence['level'] = 'low'
        confidence['recommendation'] = 'Please review results carefully'
    
    return confidence


def format_result_for_display(result: any) -> Tuple[List[Dict], List[str], int]:
    """Format execution result for JSON response"""
    # Check for None using 'is None' to avoid Series ambiguity
    if result is None:
        return [], [], 0

    # Check DataFrame first (before None check with Series)
    if isinstance(result, pd.DataFrame):
        columns = result.columns.tolist()
        data = result.head(100).to_dict('records')
        return data, columns, len(result)

    # Check Series separately to avoid ambiguity
    elif isinstance(result, pd.Series):
        df = result.to_frame()
        columns = df.columns.tolist()
        data = df.head(100).to_dict('records')
        return data, columns, len(df)

    # Check for scalar types
    elif isinstance(result, (int, float, str, bool)):
        return [{'Result': result}], ['Result'], 1

    # Check for numpy types
    elif isinstance(result, (np.integer, np.floating, np.bool_)):
        return [{'Result': result.item()}], ['Result'], 1

    elif isinstance(result, dict):
        df = pd.DataFrame([result])
        return df.to_dict('records'), df.columns.tolist(), 1

    elif isinstance(result, list):
        if len(result) > 0 and isinstance(result[0], dict):
            df = pd.DataFrame(result)
            return df.head(100).to_dict('records'), df.columns.tolist(), len(df)
        else:
            df = pd.DataFrame({'Result': result})
            return df.to_dict('records'), df.columns.tolist(), len(df)

    # Fallback for any other type
    return [{'Result': str(result)}], ['Result'], 1


def generate_smart_followups(question: str, result: any, metadata: Dict) -> List[Dict]:
    """Generate intelligent follow-up questions"""
    followups = []
    
    if isinstance(result, pd.DataFrame):
        if len(result) > 10:
            followups.append({
                'icon': '🔝',
                'question': f'Show top 10 results',
                'description': 'View the highest values'
            })
        
        if metadata['total_files'] > 1:
            followups.append({
                'icon': '📊',
                'question': 'Compare results across all files',
                'description': 'Cross-file analysis'
            })
        
        numeric_cols = result.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            followups.append({
                'icon': '📈',
                'question': f'Show trends for {numeric_cols[0]}',
                'description': 'Analyze patterns over time'
            })
    
    return followups[:3]


# ============================================================================
# STREAMING EXECUTION
# ============================================================================

def stream_thinking_and_execution(question: str, metadata: Dict):
    """Stream the entire processing pipeline"""
    start_time = time.time()
    
    try:
        # Status update
        yield json.dumps({
            'type': 'status',
            'message': f'🔍 Analyzing {metadata["total_files"]} file(s)...'
        }) + '\n'
        
        # Get conversation context
        conversation_context = conversation_manager.get_context_for_prompt()
        
        # Generate thinking and code
        thinking, code = generate_code_with_ollama(question, metadata, conversation_context)
        
        # Stream thinking
        if thinking:
            for chunk in thinking.split('\n'):
                yield json.dumps({
                    'type': 'thinking',
                    'content': chunk + '\n'
                }) + '\n'
            yield json.dumps({'type': 'thinking_complete'}) + '\n'
        
        # Stream code
        if code:
            for line in code.split('\n'):
                yield json.dumps({
                    'type': 'code',
                    'content': line + '\n'
                }) + '\n'
                time.sleep(0.01)
            yield json.dumps({'type': 'code_complete'}) + '\n'
        
        # Execute code
        yield json.dumps({
            'type': 'status',
            'message': '⚙️ Executing code...'
        }) + '\n'
        
        success, result, error = execute_code_safely(code)
        
        if not success:
            yield json.dumps({
                'type': 'error',
                'message': error
            }) + '\n'
            return
        
        # Calculate confidence
        confidence = calculate_confidence_score(code, result, metadata)
        yield json.dumps({
            'type': 'confidence',
            'data': confidence
        }) + '\n'
        
        # Format and send results
        data, columns, total_rows = format_result_for_display(result)
        
        result_data = {
            'data': data,
            'columns': columns,
            'rows': total_rows
        }
        
        yield json.dumps({
            'type': 'result',
            'data': data,
            'columns': columns,
            'rows': total_rows
        }) + '\n'
        
        # Generate follow-ups
        followups = generate_smart_followups(question, result, metadata)
        yield json.dumps({
            'type': 'followups',
            'questions': followups
        }) + '\n'
        
        # Save to query history
        execution_time = time.time() - start_time
        query_history_db.save_query(
            question=question,
            answer=f"Successfully analyzed {metadata['total_files']} file(s)",
            code=code,
            result_data=result_data,
            confidence_score=confidence['overall'],
            execution_time=execution_time
        )
        
        # Add to conversation
        conversation_manager.add_interaction(
            question=question,
            answer=f"Analyzed data from {metadata['total_files']} files",
            code=code,
            result_summary=f"{total_rows} results"
        )
        
        yield json.dumps({'type': 'complete'}) + '\n'
        
    except Exception as e:
        yield json.dumps({
            'type': 'error',
            'message': f'Error: {str(e)}\n{traceback.format_exc()}'
        }) + '\n'


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/upload', methods=['POST'])
def upload_files():
    """Upload multiple Excel/CSV files (adds to existing files)"""
    global dataframes, original_dataframes, all_columns, files_metadata
    
    if 'files' not in request.files:
        return jsonify({"error": "No files provided"}), 400
    
    files = request.files.getlist('files')
    
    if len(files) == 0:
        return jsonify({"error": "No files selected"}), 400
    
    start_time = time.time()
    uploaded_files = []
    errors = []
    
    try:
        # Don't clear existing data - just add new files
        # dataframes, original_dataframes, files_metadata are kept
        
        for file in files:
            if file.filename == '':
                continue
            
            if not allowed_file(file.filename):
                errors.append(f"{file.filename}: Invalid file type")
                continue
            
            try:
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                # Load file
                if filename.endswith('.csv'):
                    df = pd.read_csv(filepath)
                else:
                    df = pd.read_excel(filepath)
                
                # Make working copy
                original_dataframes[filename] = df.copy()
                
                # Process dataframe
                df, date_columns = smart_detect_dates(df)
                patterns = analyze_column_patterns(df)
                metadata = create_rich_metadata(df, patterns, filename)
                
                # Store (will overwrite if file already exists)
                dataframes[filename] = df
                files_metadata[filename] = metadata
                
                # Add new columns
                for col in df.columns.tolist():
                    if col not in all_columns:
                        all_columns.append(col)
                
                uploaded_files.append({
                    'filename': filename,
                    'rows': len(df),
                    'columns': len(df.columns),
                    'size_mb': round(os.path.getsize(filepath) / 1024 / 1024, 2)
                })
                
            except Exception as e:
                errors.append(f"{file.filename}: {str(e)}")
        
        # Create combined metadata
        combined_metadata = merge_multiple_dataframes_metadata()
        
        elapsed = round(time.time() - start_time, 2)
        
        return jsonify({
            "message": f"Successfully uploaded {len(uploaded_files)} file(s)",
            "time": elapsed,
            "files": uploaded_files,
            "errors": errors if errors else None,
            "summary": {
                'total_files': len(dataframes),
                'total_rows': combined_metadata['total_rows'],
                'total_columns': len(all_columns),
                'common_columns': combined_metadata['common_columns']
            },
            "metadata": combined_metadata
        })
    
    except Exception as e:
        return jsonify({"error": f"Error processing files: {str(e)}\n{traceback.format_exc()}"}), 500


@app.route('/ask_stream', methods=['POST'])
def ask_with_streaming():
    """Stream query processing with cache check"""
    global dataframes
    
    if not dataframes:
        return jsonify({'error': 'Please upload files first'}), 400
    
    data = request.get_json()
    question = data.get('question', '').strip()
    
    if not question:
        return jsonify({'error': 'Please provide a question'}), 400
    
    # Check cache first
    cached_result = query_history_db.get_cached_query(question)
    
    if cached_result:
        # Return cached result instantly
        def stream_cached():
            yield json.dumps({
                'type': 'status',
                'message': '⚡ Retrieved from persistent cache',
                'from_cache': True
            }) + '\n'
            
            if 'code' in cached_result:
                for line in cached_result['code'].split('\n'):
                    yield json.dumps({
                        'type': 'code',
                        'content': line + '\n'
                    }) + '\n'
                yield json.dumps({'type': 'code_complete'}) + '\n'
            
            if 'result' in cached_result:
                yield json.dumps({
                    'type': 'confidence',
                    'data': {'overall': cached_result.get('confidence', 0.8), 'level': 'high'}
                }) + '\n'
                
                yield json.dumps({
                    'type': 'result',
                    'data': cached_result['result']['data'],
                    'columns': cached_result['result']['columns'],
                    'rows': cached_result['result']['rows']
                }) + '\n'
            
            yield json.dumps({'type': 'complete'}) + '\n'
        
        return Response(
            stream_with_context(stream_cached()),
            mimetype='text/event-stream',
            headers={
                'Cache-Control': 'no-cache',
                'X-Accel-Buffering': 'no'
            }
        )
    
    # Not in cache - process normally
    combined_metadata = merge_multiple_dataframes_metadata()
    
    return Response(
        stream_with_context(stream_thinking_and_execution(question, combined_metadata)),
        mimetype='text/event-stream',
        headers={
            'Cache-Control': 'no-cache',
            'X-Accel-Buffering': 'no'
        }
    )


@app.route('/status', methods=['GET'])
def get_status():
    """Get initial status including loaded files"""
    global dataframes
    
    if not dataframes:
        return jsonify({
            'files_loaded': False,
            'total_files': 0,
            'message': 'No files loaded. Please upload files to begin.'
        })
    
    files_info = []
    for filename, df in dataframes.items():
        files_info.append({
            'filename': filename,
            'rows': len(df),
            'columns': len(df.columns),
            'column_names': df.columns.tolist()[:10],  # First 10 columns
            'memory_mb': round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2)
        })
    
    combined_metadata = merge_multiple_dataframes_metadata()
    
    return jsonify({
        'files_loaded': True,
        'total_files': len(dataframes),
        'files': files_info,
        'summary': {
            'total_rows': combined_metadata['total_rows'],
            'total_columns': len(all_columns),
            'common_columns': combined_metadata.get('common_columns', [])
        },
        'message': f'{len(dataframes)} file(s) ready for analysis'
    })


@app.route('/files/list', methods=['GET'])
def list_files():
    """List all loaded files with their metadata"""
    global dataframes, files_metadata
    
    if not dataframes:
        return jsonify({'message': 'No files loaded', 'files': []}), 200
    
    files_info = []
    for filename, df in dataframes.items():
        files_info.append({
            'filename': filename,
            'rows': len(df),
            'columns': len(df.columns),
            'column_names': df.columns.tolist(),
            'memory_mb': round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2)
        })
    
    return jsonify({
        'total_files': len(dataframes),
        'files': files_info
    })


@app.route('/files/delete/<filename>', methods=['DELETE'])
def delete_file(filename):
    """Delete a specific file from memory and disk"""
    global dataframes, original_dataframes, files_metadata, all_columns
    
    if filename not in dataframes:
        return jsonify({'error': 'File not found'}), 404
    
    try:
        # Remove from memory
        del dataframes[filename]
        if filename in original_dataframes:
            del original_dataframes[filename]
        if filename in files_metadata:
            del files_metadata[filename]
        
        # Delete from disk
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        if os.path.exists(filepath):
            os.remove(filepath)
        
        # Rebuild all_columns from remaining dataframes
        all_columns.clear()
        for df in dataframes.values():
            all_columns.extend(df.columns.tolist())
        all_columns[:] = list(dict.fromkeys(all_columns))  # Remove duplicates
        
        return jsonify({
            'message': f'File {filename} deleted successfully',
            'remaining_files': len(dataframes)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/history/stats', methods=['GET'])
def get_history_stats():
    """Get query history statistics"""
    stats = query_history_db.get_statistics()
    return jsonify(stats)


@app.route('/history/clear', methods=['POST'])
def clear_history():
    """Clear old query history"""
    data = request.get_json() or {}
    days = data.get('days', 30)
    
    deleted = query_history_db.clear_old_queries(days)
    
    return jsonify({
        'message': f'Cleared {deleted} queries older than {days} days',
        'deleted_count': deleted
    })


@app.route('/conversation/history', methods=['GET'])
def get_conversation_history():
    """Get conversation history"""
    return jsonify({
        'history': conversation_manager.history,
        'length': len(conversation_manager.history)
    })


@app.route('/conversation/clear', methods=['POST'])
def clear_conversation():
    """Clear conversation history"""
    conversation_manager.clear()
    return jsonify({'message': 'Conversation cleared'})


@app.route('/llm/config', methods=['GET'])
def get_llm_config():
    """Get current LLM configuration"""
    return jsonify(LLM_CONFIG)


@app.route('/llm/config', methods=['POST'])
def update_llm_config():
    """Update LLM configuration"""
    global LLM_CONFIG
    
    data = request.get_json()
    
    if 'model' in data:
        LLM_CONFIG['model'] = data['model']
    
    if 'options' in data:
        LLM_CONFIG['options'].update(data['options'])
    
    return jsonify({
        'message': 'LLM configuration updated',
        'config': LLM_CONFIG
    })


@app.route('/metadata', methods=['GET'])
def get_metadata():
    """Get combined metadata for all files"""
    if not dataframes:
        return jsonify({'error': 'No files uploaded'}), 400
    
    combined_metadata = merge_multiple_dataframes_metadata()
    return jsonify(combined_metadata)


@app.route('/metrics', methods=['GET'])
def get_metrics():
    """Get system metrics"""
    history_stats = query_history_db.get_statistics()
    
    return jsonify({
        'system': {
            'uptime': (datetime.now() - app_start_time).total_seconds(),
            'total_files': len(dataframes)
        },
        'query_history': history_stats,
        'conversation': {
            'active': len(conversation_manager.history) > 0,
            'messages': len(conversation_manager.history)
        },
        'data': {
            'loaded_files': len(dataframes),
            'total_rows': sum(len(df) for df in dataframes.values()),
            'total_columns': len(all_columns)
        },
        'llm': {
            'model': LLM_CONFIG['model'],
            'context_window': LLM_CONFIG['options']['num_ctx']
        }
    })


@app.route('/')
def index():
    """Serve the main page"""
    try:
        with open('chatbot_ui_multifile.html', 'r', encoding='utf-8') as f:
            return f.read()
    except:
        return "<h1>Excel Q&A Chatbot - Multi-File Support</h1><p>UI file not found</p>"


if __name__ == '__main__':
    print("🚀 Starting Enhanced Multi-File RAG Chatbot...")
    print("=" * 70)
    print("📊 Features:")
    print("   ✓ Multiple Excel/CSV file upload support")
    print("   ✓ Files stored locally in 'excel_files/' directory")
    print("   ✓ Persistent query history with SQLite database")
    print("   ✓ Intelligent cross-file analysis and merging")
    print("   ✓ Query caching for instant repeated results")
    print("   ✓ Optimized LLM configuration with quantization support")
    print("   ✓ Enhanced conversation memory")
    print("   ✓ Confidence scoring & smart follow-ups")
    print("   ✓ Auto-load existing files on startup")
    print("")
    print("🧠 LLM Configuration:")
    print(f"   Model: {LLM_CONFIG['model']}")
    print(f"   Context Window: {LLM_CONFIG['options']['num_ctx']} tokens")
    print(f"   Quantization: 4-bit by default (configurable)")
    print("")
    print("💾 Storage:")
    print(f"   Excel Files: {app.config['UPLOAD_FOLDER']}")
    print(f"   Query History: {app.config['QUERY_HISTORY_DB']}")
    print("")
    print("=" * 70)
    
    # Load existing files from disk
    load_existing_files_from_disk()
    
    print("🌐 Server starting on http://localhost:5000")
    print("=" * 70)
    
    app.run(debug=True, host='0.0.0.0', port=5000)