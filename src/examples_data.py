from dataclasses import dataclass
from typing import List, Dict, Optional

@dataclass
class CodeSample:
    code: str
    reference_summary: str
    language: str
    complexity: int
    file_path: Optional[str] = None

PYTHON_EXAMPLES = [

    CodeSample(
        code="""
class CircuitBreaker:
    def __init__(self, failure_threshold: int = 5, reset_timeout: int = 60):
        self.failure_threshold = failure_threshold
        self.reset_timeout = reset_timeout
        self.failures = 0
        self.last_failure_time = 0
        self.state = "CLOSED"
        self._lock = threading.Lock()
    
    def __call__(self, func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            if not self._should_allow_request():
                raise CircuitBreakerOpenError("Circuit breaker is OPEN")
            
            try:
                result = await func(*args, **kwargs)
                self._handle_success()
                return result
            except Exception as e:
                self._handle_failure()
                raise e
        return wrapper
    
    def _should_allow_request(self) -> bool:
        with self._lock:
            if self.state == "OPEN":
                if time.time() - self.last_failure_time >= self.reset_timeout:
                    self.state = "HALF_OPEN"
                    return True
                return False
            return True
    
    def _handle_success(self) -> None:
        with self._lock:
            if self.state == "HALF_OPEN":
                self.state = "CLOSED"
            self.failures = 0
    
    def _handle_failure(self) -> None:
        with self._lock:
            self.failures += 1
            self.last_failure_time = time.time()
            if self.failures >= self.failure_threshold:
                self.state = "OPEN\"""",
        reference_summary="Thread-safe circuit breaker implementation with three states (CLOSED, OPEN, HALF-OPEN). Handles automatic failure detection and recovery with configurable thresholds.",
        language="python",
        complexity=5
    ),

    CodeSample(
        code="""
def flatten_nested_json(nested_json: Dict, parent_key: str = '', sep: str = '.') -> Dict[str, Any]:
    
    items: List = []
    for k, v in nested_json.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_nested_json(v, new_key, sep).items())
        elif isinstance(v, list):
            for i, item in enumerate(v):
                if isinstance(item, dict):
                    items.extend(flatten_nested_json(item, f"{new_key}{sep}{i}", sep).items())
                else:
                    items.append((f"{new_key}{sep}{i}", item))
        else:
            items.append((new_key, v))
    return dict(items)""",
        reference_summary="Recursively flatten nested JSON/dictionary structure into single level with customizable separator for nested keys.",
        language="python",
        complexity=4
    ),

    CodeSample(
        code="""
class CustomJSONEncoder(json.JSONEncoder):
   
    def default(self, obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        if isinstance(obj, Decimal):
            return str(obj)
        if isinstance(obj, bytes):
            return obj.decode('utf-8')
        if dataclasses.is_dataclass(obj):
            return dataclasses.asdict(obj)
        if isinstance(obj, Enum):
            return obj.value
        if hasattr(obj, 'to_dict'):
            return obj.to_dict()
        if hasattr(obj, '__dict__'):
            return obj.__dict__
        return super().default(obj)""",
        reference_summary="Extended JSON encoder supporting datetime, Decimal, bytes, dataclasses, enums, and custom objects with to_dict method.",
        language="python",
        complexity=3
    ),

    CodeSample(
        code="""
class AsyncBoundedSemaphore:
    
    def __init__(self, value: int):
        self._value = value
        self._max_value = value
        self._waiters: Deque = collections.deque()
        self._lock = asyncio.Lock()
    
    async def acquire(self):
        async with self._lock:
            while self._value <= 0:
                fut = asyncio.get_running_loop().create_future()
                self._waiters.append(fut)
                try:
                    await fut
                except:
                    fut.cancel()
                    if not fut.cancelled():
                        self._waiters.remove(fut)
                    raise
            self._value -= 1
    
    async def release(self):
        async with self._lock:
            if self._value >= self._max_value:
                raise ValueError("Semaphore released too many times")
            self._value += 1
            while self._waiters and self._value > 0:
                waiter = self._waiters.popleft()
                if not waiter.done():
                    waiter.set_result(None)""",
        reference_summary="Asynchronous bounded semaphore implementation with FIFO waiter queue. Prevents over-releasing with max value check.",
        language="python",
        complexity=5
    ),

    CodeSample(
        code="""
def validate_schema(data: Dict[str, Any], schema: Dict[str, Any]) -> List[str]:
    
    errors = []
    
    def _validate_type(value: Any, expected_type: str, path: str) -> None:
        type_mapping = {
            'string': str,
            'integer': int,
            'number': (int, float),
            'boolean': bool,
            'array': list,
            'object': dict
        }
        if not isinstance(value, type_mapping.get(expected_type, object)):
            errors.append(f"{path}: expected {expected_type}, got {type(value).__name__}")
    
    def _validate_recursive(data: Any, schema: Dict, path: str = '') -> None:
        if 'type' in schema:
            _validate_type(data, schema['type'], path)
        
        if schema.get('type') == 'object' and isinstance(data, dict):
            for prop, prop_schema in schema.get('properties', {}).items():
                if prop in data:
                    _validate_recursive(data[prop], prop_schema, f"{path}.{prop}" if path else prop)
                elif prop_schema.get('required', False):
                    errors.append(f"Missing required property: {prop}")
        
        if schema.get('type') == 'array' and isinstance(data, list):
            for i, item in enumerate(data):
                _validate_recursive(item, schema['items'], f"{path}[{i}]")
    
    _validate_recursive(data, schema)
    return errors""",
        reference_summary="Schema validator for nested data structures. Supports type checking, required fields, and nested object/array validation with detailed error reporting.",
        language="python",
        complexity=4
    ),

    CodeSample(
        code="""
class Observable:
    
    def __init__(self):
        self._observers: List[Callable[[Any], None]] = []
        self._value = None
    
    def subscribe(self, observer: Callable[[Any], None]) -> Callable[[], None]:
        self._observers.append(observer)
        def unsubscribe():
            if observer in self._observers:
                self._observers.remove(observer)
        return unsubscribe
    
    def notify(self, value: Any) -> None:
        self._value = value
        for observer in self._observers:
            try:
                observer(value)
            except Exception as e:
                logging.error(f"Error in observer: {e}")
    
    @property
    def value(self) -> Any:
        return self._value""",
        reference_summary="Type-hinted implementation of observer pattern with subscription management and error handling.",
        language="python",
        complexity=3
    ),

    CodeSample(
        code="""
from typing import TypeVar, Generic

T = TypeVar('T')

class LinkedList(Generic[T]):
    
    class Node:
        def __init__(self, value: T):
            self.value = value
            self.next: Optional['LinkedList.Node'] = None
    
    def __init__(self):
        self.head: Optional[LinkedList.Node] = None
        self.tail: Optional[LinkedList.Node] = None
        self._size = 0
    
    def append(self, value: T) -> None:
        new_node = self.Node(value)
        if not self.head:
            self.head = new_node
            self.tail = new_node
        else:
            self.tail.next = new_node
            self.tail = new_node
        self._size += 1
    
    def __iter__(self):
        current = self.head
        while current:
            yield current.value
            current = current.next
    
    def __len__(self):
        return self._size""",
        reference_summary="Generic linked list implementation with type hints and iterator protocol support. Features O(1) append operations.",
        language="python",
        complexity=4
    ),

    CodeSample(
        code="""
class CacheDecorator:
   
    def __init__(self, ttl_seconds: int = 300):
        self.ttl_seconds = ttl_seconds
        self.cache: Dict[str, Tuple[Any, float]] = {}
    
    def __call__(self, func):
        def generate_key(*args, **kwargs):
            key_parts = [func.__name__]
            key_parts.extend(str(arg) for arg in args)
            key_parts.extend(f"{k}:{v}" for k, v in sorted(kwargs.items()))
            return "|".join(key_parts)
        
        def wrapper(*args, **kwargs):
            key = generate_key(*args, **kwargs)
            now = time.time()
            
            if key in self.cache:
                value, timestamp = self.cache[key]
                if now - timestamp <= self.ttl_seconds:
                    return value
                
            result = func(*args, **kwargs)
            self.cache[key] = (result, now)
            return result
        
        return wrapper""",
        reference_summary="Method decorator implementing caching with time-to-live (TTL) support. Generates cache keys based on method name and arguments.",
        language="python",
        complexity=3
    ),

    CodeSample(
        code="""
class ConnectionPool:
    
    def __init__(self, create_conn_fn: Callable[[], Any], max_size: int = 10):
        self.create_conn = create_conn_fn
        self.max_size = max_size
        self.pool: Queue = Queue(maxsize=max_size)
        self.size = 0
        self._lock = threading.Lock()
    
    def get_connection(self, timeout: Optional[float] = None) -> Any:
        try:
            return self.pool.get(timeout=timeout)
        except Empty:
            with self._lock:
                if self.size < self.max_size:
                    self.size += 1
                    return self.create_conn()
                raise PoolExhaustedError("Connection pool exhausted")
    
    def return_connection(self, conn: Any) -> None:
        try:
            self.pool.put(conn, block=False)
        except Full:
            self.size -= 1""",
        reference_summary="Thread-safe connection pool with maximum size limit. Manages connection lifecycle and handles pool exhaustion.",
        language="python",
        complexity=4
    ),

    CodeSample(
        code="""
class EventEmitter:
    
    def __init__(self):
        self._events: Dict[str, List[Callable]] = defaultdict(list)
        self._async_events: Dict[str, List[Callable]] = defaultdict(list)
    
    def on(self, event: str, callback: Callable) -> None:
        if asyncio.iscoroutinefunction(callback):
            self._async_events[event].append(callback)
        else:
            self._events[event].append(callback)
    
    def off(self, event: str, callback: Callable) -> None:
        if asyncio.iscoroutinefunction(callback):
            self._async_events[event].remove(callback)
        else:
            self._events[event].remove(callback)
    
    async def emit(self, event: str, *args, **kwargs) -> None:
        # Handle synchronous events
        for callback in self._events[event]:
            try:
                callback(*args, **kwargs)
            except Exception as e:
                logging.error(f"Error in event handler: {e}")
        
        # Handle asynchronous events
        await asyncio.gather(
            *(callback(*args, **kwargs) for callback in self._async_events[event]),
            return_exceptions=True
        )""",
        reference_summary="Event emitter supporting both synchronous and asynchronous event handlers with error handling.",
        language="python",
        complexity=4
    ),

    CodeSample(
    code="""
class RateLimiter:
    def __init__(self, max_requests: int, time_window: float):
        self.max_requests = max_requests
        self.time_window = time_window
        self.requests = collections.deque()
        self._lock = asyncio.Lock()
    
    async def acquire(self) -> bool:
        async with self._lock:
            now = time.time()
            
            # Remove expired timestamps
            while self.requests and self.requests[0] <= now - self.time_window:
                self.requests.popleft()
            
            if len(self.requests) >= self.max_requests:
                return False
                
            self.requests.append(now)
            return True
            
    async def __aenter__(self):
        if not await self.acquire():
            raise RateLimitExceeded("Rate limit exceeded")
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass""",
    reference_summary="Async-compatible rate limiter using sliding window algorithm. Provides context manager interface and thread-safe request tracking.",
    language="python",
    complexity=4
),

CodeSample(
    code="""
def memoize(maxsize: int = 128, ttl: int = 300):
    cache = {}
    lock = threading.Lock()
    
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            key = (func.__name__, args, frozenset(kwargs.items()))
            with lock:
                if key in cache:
                    result, timestamp = cache[key]
                    if time.time() - timestamp <= ttl:
                        return result
                    else:
                        del cache[key]
                
                result = func(*args, **kwargs)
                
                if len(cache) >= maxsize:
                    oldest_key = min(cache.items(), key=lambda x: x[1][1])[0]
                    del cache[oldest_key]
                    
                cache[key] = (result, time.time())
                return result
        return wrapper
    return decorator""",
    reference_summary="Thread-safe memoization decorator with LRU cache and time-to-live (TTL) support. Features configurable cache size and automatic expired entry cleanup.",
    language="python",
    complexity=4
),

CodeSample(
    code="""
class EventEmitter:
    def __init__(self):
        self._events = collections.defaultdict(list)
        self._lock = asyncio.Lock()
    
    async def on(self, event: str, callback: Callable):
        async with self._lock:
            self._events[event].append(callback)
            
    async def off(self, event: str, callback: Callable):
        async with self._lock:
            if event in self._events:
                self._events[event].remove(callback)
                if not self._events[event]:
                    del self._events[event]
    
    async def emit(self, event: str, *args, **kwargs):
        async with self._lock:
            if event not in self._events:
                return
            
            callbacks = self._events[event].copy()
            
        # Execute callbacks outside the lock
        results = []
        for callback in callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    result = await callback(*args, **kwargs)
                else:
                    result = callback(*args, **kwargs)
                results.append(result)
            except Exception as e:
                logger.error(f"Error in event handler: {e}")
                
        return results""",
    reference_summary="Asynchronous event emitter with support for both sync and async event handlers. Features thread-safe event registration and error handling.",
    language="python",
    complexity=4
),

    CodeSample(
        code="""
def extract_metadata(file_url: str) -> Dict[str, str]:
    
    Extract metadata from media file URL.
    Returns dictionary of metadata values.
    
    metadata = {}
    response = requests.head(file_url)
    metadata['content_type'] = response.headers.get('Content-Type')
    metadata['size'] = response.headers.get('Content-Length')
    metadata['last_modified'] = response.headers.get('Last-Modified')
    return metadata""",
        reference_summary="Extract metadata from media file URL.",
        language="python",
        complexity=2
    ),

    CodeSample(
        code="""
def parse_config_string(config_str: str) -> Dict[str, Any]:
    
    result = {}
    for line in config_str.splitlines():
        if '=' in line:
            key, value = line.split('=', 1)
            result[key.strip()] = value.strip()
    return result""",
        reference_summary="str -> dict\nConvert configuration string to dictionary.\nFrom config parser.",
        language="python",
        complexity=2
    ),

    CodeSample(
        code="""
def get_service_status(service_name: str) -> str:
    
    try:
        service = get_service_client().get_service(service_name)
        return service.status
    except Exception as e:
        raise ServiceError(f"Error getting status: {str(e)}")""",
        reference_summary="Get current status of specified service. Returns status string or raises ServiceError",
        language="python",
        complexity=2
    ),

    CodeSample(
        code="""
class DocumentProcessor:
    
    def __init__(self):
        self.pre_processors: List[Callable[[str], str]] = []
        self.processors: List[Callable[[str], str]] = []
        self.post_processors: List[Callable[[str], str]] = []
        
    def add_pre_processor(self, func: Callable[[str], str]) -> None:
        self.pre_processors.append(func)
        
    def add_processor(self, func: Callable[[str], str]) -> None:
        self.processors.append(func)
        
    def add_post_processor(self, func: Callable[[str], str]) -> None:
        self.post_processors.append(func)
        
    def process(self, text: str) -> str:
        # Pre-processing phase
        for pre_proc in self.pre_processors:
            text = pre_proc(text)
            
        # Main processing phase
        for proc in self.processors:
            text = proc(text)
            
        # Post-processing phase
        for post_proc in self.post_processors:
            text = post_proc(text)
            
        return text""",
        reference_summary="Pipeline pattern implementation for document processing with pre-, main-, and post-processing hooks.",
        language="python",
        complexity=3
    ),

    CodeSample(
        code="""
class PriorityQueue[T]:
   
    def __init__(self, key: Callable[[T], float]):
        self.key = key
        self._queue: List[T] = []
        
    def push(self, item: T) -> None:
        heapq.heappush(self._queue, (self.key(item), item))
        
    def pop(self) -> T:
        if not self._queue:
            raise IndexError("Queue is empty")
        return heapq.heappop(self._queue)[1]
        
    def peek(self) -> T:
        if not self._queue:
            raise IndexError("Queue is empty")
        return self._queue[0][1]
        
    def __len__(self) -> int:
        return len(self._queue)
        
    def __bool__(self) -> bool:
        return bool(self._queue)""",
        reference_summary="Generic priority queue implementation using heap queue with custom key function for priority calculation.",
        language="python",
        complexity=3
    ),

    CodeSample(
        code="""
def memoize_async(maxsize: Optional[int] = None, ttl: Optional[int] = None):
    
    cache = {}
    timestamps = {}
    lock = asyncio.Lock()

    def _is_expired(key: str) -> bool:
        if ttl is None:
            return False
        return time.time() - timestamps[key] > ttl

    def decorator(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            key = str((args, sorted(kwargs.items())))
            
            async with lock:
                if key in cache and not _is_expired(key):
                    return cache[key]
                
                result = await func(*args, **kwargs)
                
                if maxsize and len(cache) >= maxsize:
                    oldest_key = min(timestamps, key=timestamps.get)
                    del cache[oldest_key]
                    del timestamps[oldest_key]
                
                cache[key] = result
                timestamps[key] = time.time()
                return result
                
        return wrapper
    return decorator""",
        reference_summary="Async memoization decorator with LRU cache, TTL support, and thread safety using asyncio lock.",
        language="python",
        complexity=4
    ),

    CodeSample(
        code="""
class StateManager:
   
    def __init__(self, max_history: int = 100):
        self.states: List[Dict] = []
        self.current_index: int = -1
        self.max_history = max_history
        
    def push_state(self, state: Dict) -> None:
        # Remove any states after current position
        if self.current_index < len(self.states) - 1:
            self.states = self.states[:self.current_index + 1]
            
        # Add new state
        self.states.append(state.copy())
        self.current_index += 1
        
        # Trim history if needed
        if len(self.states) > self.max_history:
            self.states.pop(0)
            self.current_index -= 1
            
    def undo(self) -> Optional[Dict]:
        if self.current_index > 0:
            self.current_index -= 1
            return self.states[self.current_index].copy()
        return None
        
    def redo(self) -> Optional[Dict]:
        if self.current_index < len(self.states) - 1:
            self.current_index += 1
            return self.states[self.current_index].copy()
        return None""",
        reference_summary="State management system with undo/redo functionality and configurable history size.",
        language="python",
        complexity=3
    ),

    CodeSample(
        code="""
class AsyncPool:
   
    def __init__(self, size: int, queue_size: int = 0):
        self.size = size
        self.tasks: Set[asyncio.Task] = set()
        self.queue = asyncio.Queue(queue_size)
        self.workers: List[asyncio.Task] = []
        self._stop = asyncio.Event()
        
    async def start(self):
        for _ in range(self.size):
            worker = asyncio.create_task(self._worker())
            self.workers.append(worker)
            
    async def stop(self):
        self._stop.set()
        await self.queue.join()
        for worker in self.workers:
            worker.cancel()
        
    async def _worker(self):
        while not self._stop.is_set():
            try:
                task = await self.queue.get()
                try:
                    await task
                finally:
                    self.queue.task_done()
            except asyncio.CancelledError:
                break
                
    async def submit(self, coro):
        await self.queue.put(coro)""",
        reference_summary="Asynchronous worker pool implementation with queue management and graceful shutdown support.",
        language="python",
        complexity=4
    ),

    CodeSample(
        code="""
class ConfigManager:
    
    def __init__(self, config_file: str):
        self._config = self._load_config(config_file)
        self._apply_env_overrides()
        
    def _load_config(self, config_file: str) -> Dict:
        with open(config_file) as f:
            return yaml.safe_load(f)
            
    def _apply_env_overrides(self):
        for key, value in os.environ.items():
            if key.startswith('APP_'):
                config_key = key[4:].lower()
                self._set_nested_value(self._config, config_key.split('_'), value)
                
    def _set_nested_value(self, config: Dict, keys: List[str], value: str):
        for key in keys[:-1]:
            config = config.setdefault(key, {})
        try:
            config[keys[-1]] = json.loads(value)
        except json.JSONDecodeError:
            config[keys[-1]] = value
            
    def get(self, key: str, default: Any = None) -> Any:
        try:
            value = self._config
            for k in key.split('.'):
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default""",
        reference_summary="Configuration manager supporting YAML files with environment variable overrides and nested key access.",
        language="python",
        complexity=3
    ),


    CodeSample(
        code="""
def validate_connection_string(conn_str: str) -> bool:

    pattern = r'^(mysql|postgresql):\/\/[a-zA-Z0-9_]+:.*@[\w\.-]+\/[\w\.-]+$'
    return bool(re.match(pattern, conn_str))""",
        reference_summary="Validate database connection string format.Returns True if valid, False otherwise.",
        language="python",
        complexity=2
    ),

    CodeSample(
        code="""
def extract_archive_contents(archive_path: str) -> List[str]:
   
    files = []
    with zipfile.ZipFile(archive_path, 'r') as archive:
        files = archive.namelist()
    return files""",
        reference_summary="str -> list\nExtract list of files from archive.\nFrom archive processor.",
        language="python",
        complexity=2
    ),

    CodeSample(
        code="""
def format_timestamp(timestamp: int) -> str:
   
    dt = datetime.fromtimestamp(timestamp)
    return dt.isoformat()""",
        reference_summary="Convert unix timestamp to formatted string.Returns ISO formatted datetime string.",
        language="python",
        complexity=1
    ),

    CodeSample(
        code="""
def parse_log_level(log_line: str) -> str:
 
    matches = re.match(r'\[(DEBUG|INFO|WARNING|ERROR)\]', log_line)
    return matches.group(1) if matches else 'UNKNOWN'""",
        reference_summary="str -> str\nExtract log level from log line.\nFrom log parser.",
        language="python",
        complexity=2
    ),

    CodeSample(
        code="""
def get_resource_path(resource_id: str) -> str:
    
    if not resource_id:
        raise ValueError("Resource ID cannot be empty")
    return f"/resources/{resource_id}/data""",
        reference_summary="Generate full resource path from ID.Returns formatted resource path string.",
        language="python",
        complexity=1
    ),

   CodeSample(
    code="""
class TaskScheduler:
    def __init__(self, max_workers: int = 5):
        self.tasks = PriorityQueue()
        self.workers = set()
        self.max_workers = max_workers
        self.running = False
        self._lock = asyncio.Lock()
        
    async def schedule(self, task: Callable, priority: int = 0, delay: float = 0):
        execution_time = time.time() + delay
        await self.tasks.put((priority, execution_time, task))
        
        if len(self.workers) < self.max_workers:
            worker = asyncio.create_task(self._worker())
            self.workers.add(worker)
    
    async def _worker(self):
        while self.running:
            try:
                priority, execution_time, task = await self.tasks.get()
                
                # Wait until execution time
                delay = execution_time - time.time()
                if delay > 0:
                    await asyncio.sleep(delay)
                
                # Execute task
                try:
                    if asyncio.iscoroutinefunction(task):
                        await task()
                    else:
                        task()
                except Exception as e:
                    logger.error(f"Task execution failed: {e}")
            except Exception as e:
                logger.error(f"Worker error: {e}")
            finally:
                self.tasks.task_done()
                
    async def start(self):
        self.running = True
        
    async def stop(self):
        self.running = False
        await self.tasks.join()
        for worker in self.workers:
            worker.cancel()
        self.workers.clear()""",
    reference_summary="Asynchronous task scheduler with priority queue and delayed execution support. Features worker pool management and graceful shutdown.",
    language="python",
    complexity=5
),

CodeSample(
    code="""
class DatabasePool:
    def __init__(self, dsn: str, min_size: int = 5, max_size: int = 20):
        self.dsn = dsn
        self.min_size = min_size
        self.max_size = max_size
        self.pool = Queue()
        self.size = 0
        self._lock = asyncio.Lock()
        
    async def initialize(self):
        async with self._lock:
            for _ in range(self.min_size):
                conn = await self._create_connection()
                await self.pool.put(conn)
    
    async def acquire(self) -> Connection:
        async with self._lock:
            if self.pool.empty() and self.size < self.max_size:
                # Create new connection if below max size
                conn = await self._create_connection()
                self.size += 1
                return conn
                
        # Wait for available connection
        try:
            return await self.pool.get()
        except asyncio.TimeoutError:
            raise PoolExhaustedError("Connection pool exhausted")
    
    async def release(self, conn: Connection):
        try:
            await self._validate_connection(conn)
            await self.pool.put(conn)
        except Exception:
            self.size -= 1
            await self._close_connection(conn)
            
    async def _create_connection(self) -> Connection:
        return await asyncpg.connect(self.dsn)
        
    async def _validate_connection(self, conn: Connection) -> bool:
        try:
            await conn.execute('SELECT 1')
            return True
        except Exception:
            return False
            
    async def _close_connection(self, conn: Connection):
        try:
            await conn.close()
        except Exception:
            pass""",
    reference_summary="Async database connection pool with connection validation and health checks. Manages minimum and maximum pool sizes with automatic connection creation.",
    language="python",
    complexity=5
),

CodeSample(
    code="""
def retry_with_backoff(max_retries: int = 3, initial_delay: float = 1.0, 
                      max_delay: float = 60.0, backoff_factor: float = 2.0,
                      retry_exceptions: Tuple[Exception] = (Exception,)):
    def decorator(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            delay = initial_delay
            last_exception = None
            
            for attempt in range(max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except retry_exceptions as e:
                    last_exception = e
                    if attempt == max_retries:
                        raise MaxRetriesExceeded(
                            f"Max retries ({max_retries}) exceeded") from e
                    
                    # Calculate next delay with exponential backoff
                    delay = min(delay * backoff_factor, max_delay)
                    
                    # Add jitter to prevent thundering herd
                    jitter = random.uniform(0, 0.1 * delay)
                    total_delay = delay + jitter
                    
                    logger.warning(
                        f"Attempt {attempt + 1} failed: {str(e)}. "
                        f"Retrying in {total_delay:.2f} seconds..."
                    )
                    
                    await asyncio.sleep(total_delay)
            
            raise last_exception
        return wrapper
    return decorator""",
    reference_summary="Async retry decorator with exponential backoff and jitter. Supports configurable retry counts, delays, and exception types.",
    language="python",
    complexity=4
),


CodeSample(
    code="""
class ObjectPool:
    def __init__(self, factory: Callable[[], Any], validator: Callable[[Any], bool],
                max_size: int = 10, max_age: int = 300):
        self.factory = factory
        self.validator = validator
        self.max_size = max_size
        self.max_age = max_age
        self.objects = collections.deque()
        self.in_use = set()
        self.creation_times = {}
        self._lock = threading.Lock()
    
    def acquire(self) -> Any:
        with self._lock:
            while self.objects:
                obj = self.objects.popleft()
                age = time.time() - self.creation_times[id(obj)]
                
                # Check if object is too old
                if age > self.max_age:
                    del self.creation_times[id(obj)]
                    continue
                    
                # Validate object
                if self.validator(obj):
                    self.in_use.add(obj)
                    return obj
                    
            # Create new object if below max size
            if len(self.in_use) < self.max_size:
                obj = self.factory()
                self.in_use.add(obj)
                self.creation_times[id(obj)] = time.time()
                return obj
                
        raise PoolExhaustedError("Object pool exhausted")
    
    def release(self, obj: Any):
        with self._lock:
            if obj not in self.in_use:
                raise ValueError("Object not from this pool")
                
            self.in_use.remove(obj)
            
            # Only return to pool if not too old
            age = time.time() - self.creation_times[id(obj)]
            if age <= self.max_age and self.validator(obj):
                self.objects.append(obj)
            else:
                del self.creation_times[id(obj)]""",
    reference_summary="Thread-safe object pool with object validation and age-based expiration. Features factory-based object creation and size limits.",
    language="python",
    complexity=4
),

CodeSample(
    code="""
class CacheManager:
    def __init__(self, max_size: int = 1000, ttl: int = 3600):
        self.max_size = max_size
        self.ttl = ttl
        self.cache = {}
        self.access_times = {}
        self.expiry_times = {}
        self._lock = threading.Lock()
    
    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            if key not in self.cache:
                return None
                
            current_time = time.time()
            
            # Check if expired
            if current_time > self.expiry_times[key]:
                self._remove_key(key)
                return None
                
            # Update access time for LRU
            self.access_times[key] = current_time
            return self.cache[key]
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None):
        with self._lock:
            current_time = time.time()
            
            # Enforce size limit
            if len(self.cache) >= self.max_size:
                self._evict_lru()
                
            # Add or update entry
            self.cache[key] = value
            self.access_times[key] = current_time
            self.expiry_times[key] = current_time + (ttl or self.ttl)
    
    def _evict_lru(self):
        if not self.access_times:
            return
            
        lru_key = min(self.access_times.items(), key=lambda x: x[1])[0]
        self._remove_key(lru_key)
    
    def _remove_key(self, key: str):
        self.cache.pop(key, None)
        self.access_times.pop(key, None)
        self.expiry_times.pop(key, None)""",
    reference_summary="Thread-safe cache manager with LRU eviction and TTL support. Features configurable cache size and per-item expiration times.",
    language="python",
    complexity=4
),

CodeSample(
    code="""
class MessageQueue:
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self.queue = collections.deque()
        self.consumers = set()
        self._lock = asyncio.Lock()
        self._message_available = asyncio.Event()
    
    async def publish(self, message: Any):
        async with self._lock:
            if len(self.queue) >= self.max_size:
                raise QueueFullError("Message queue is full")
                
            self.queue.append(message)
            self._message_available.set()
    
    async def subscribe(self) -> AsyncGenerator:
        consumer = asyncio.Queue()
        
        async with self._lock:
            self.consumers.add(consumer)
        
        try:
            while True:
                message = await consumer.get()
                yield message
                consumer.task_done()
        finally:
            async with self._lock:
                self.consumers.remove(consumer)
    
    async def start(self):
        while True:
            await self._message_available.wait()
            
            async with self._lock:
                # Process all available messages
                while self.queue and self.consumers:
                    message = self.queue.popleft()
                    
                    # Distribute to all consumers
                    for consumer in self.consumers:
                        await consumer.put(message)
                        
                if not self.queue:
                    self._message_available.clear()""",
    reference_summary="Async message queue with publisher-subscriber pattern support. Features message broadcasting and backpressure handling.",
    language="python",
    complexity=5
),

CodeSample(
    code="""
class FileWatcher:
    def __init__(self, directory: str, patterns: List[str], recursive: bool = True):
        self.directory = directory
        self.patterns = patterns
        self.recursive = recursive
        self.observers = set()
        self._running = False
        self._watch_thread = None
        self._lock = threading.Lock()
    
    def start(self):
        if self._running:
            return
            
        self._running = True
        self._watch_thread = threading.Thread(target=self._watch)
        self._watch_thread.daemon = True
        self._watch_thread.start()
    
    def stop(self):
        self._running = False
        if self._watch_thread:
            self._watch_thread.join()
            
    def add_observer(self, callback: Callable[[str, str], None]):
        with self._lock:
            self.observers.add(callback)
            
    def remove_observer(self, callback: Callable[[str, str], None]):
        with self._lock:
            self.observers.discard(callback)
    
    def _watch(self):
        prev_mtimes = {}
        
        while self._running:
            try:
                current_mtimes = {}
                
                # Scan directory
                for pattern in self.patterns:
                    for path in glob.glob(os.path.join(self.directory, pattern),
                                        recursive=self.recursive):
                        try:
                            mtime = os.path.getmtime(path)
                            current_mtimes[path] = mtime
                            
                            if path not in prev_mtimes:
                                self._notify_observers("created", path)
                            elif mtime != prev_mtimes[path]:
                                self._notify_observers("modified", path)
                        except OSError:
                            continue
                
                # Check for deletions
                for path in prev_mtimes:
                    if path not in current_mtimes:
                        self._notify_observers("deleted", path)
                
                prev_mtimes = current_mtimes
                time.sleep(1)
                
            except Exception as e:
                logger.error(f"Error in file watcher: {e}")
                
    def _notify_observers(self, event_type: str, path: str):
        with self._lock:
            for observer in self.observers:
                try:
                    observer(event_type, path)
                except Exception as e:
                    logger.error(f"Error in observer: {e}")""",
    reference_summary="Thread-safe file watcher with observer pattern for file system events. Supports pattern matching and recursive directory monitoring.",
    language="python",
    complexity=4
),


    CodeSample(
        code="""
def extract_nested_values(data: Dict[str, Any], key_path: str) -> List[Any]:
   
    keys = key_path.split('.')
    values = []
    
    def _extract(d: Dict[str, Any], remaining_keys: List[str]):
        if not remaining_keys:
            values.append(d)
            return
        key = remaining_keys[0]
        if isinstance(d, dict):
            if key in d:
                _extract(d[key], remaining_keys[1:])
        elif isinstance(d, list):
            for item in d:
                if isinstance(item, dict) and key in item:
                    _extract(item[key], remaining_keys[1:])
    
    _extract(data, keys)
    return values""",
        reference_summary="Extract values from nested dictionary using dot notation path. Returns list of all matching values found at the specified path.",
        language="python",
        complexity=4
    ),

    CodeSample(
        code="""
def validate_json_schema(data: Dict[str, Any], schema_file: str) -> Tuple[bool, List[str]]:
    
    with open(schema_file) as f:
        schema = json.load(f)
    
    validator = jsonschema.Draft7Validator(schema)
    errors = sorted(validator.iter_errors(data), key=lambda e: e.path)
    
    error_messages = [
        f"{'.'.join(str(p) for p in error.path)}: {error.message}"
        for error in errors
    ]
    
    return (len(error_messages) == 0, error_messages)""",
        reference_summary="Validate JSON data against schema definition. Returns validation status and list of validation errors.",
        language="python",
        complexity=3
    ),]
    

JAVA_EXAMPLES = [

    CodeSample(
        code="""
@CheckReturnValue
@NonNull
@SchedulerSupport(SchedulerSupport.COMPUTATION)
public static <T> Observable<T> bufferWithBackpressure(
        Observable<T> source,
        int maxSize,
        TimeUnit timeUnit,
        int timeSpan) {
    ObjectHelper.requireNonNull(source, "source is null");
    ObjectHelper.requirePositive(maxSize, "maxSize");
    ObjectHelper.requireNonNull(timeUnit, "timeUnit is null");
    
    return RxJavaPlugins.onAssembly(new ObservableBufferBoundary<>(
        source, maxSize, timeSpan, timeUnit, Schedulers.computation()));
}""",
        reference_summary="""
Creates an Observable that buffers items with both size and time constraints, applying backpressure.
@param source the source Observable to buffer
@param maxSize maximum number of items in each buffer
@param timeUnit the time unit for the time span
@param timeSpan the time span for buffering
@return Observable emitting buffered items""",
        language="java",
        complexity=4
    ),

    CodeSample(
        code="""
@CheckReturnValue
@NonNull
@SchedulerSupport(SchedulerSupport.NONE)
public static <T> Observable<T> retryWithExponentialBackoff(
        Observable<T> source,
        int maxRetries,
        long initialDelay,
        long maxDelay,
        TimeUnit unit) {
    ObjectHelper.requireNonNull(source, "source is null");
    ObjectHelper.requirePositive(maxRetries, "maxRetries");
    ObjectHelper.requirePositive(initialDelay, "initialDelay");
    ObjectHelper.requirePositive(maxDelay, "maxDelay");
    
    return RxJavaPlugins.onAssembly(new ObservableRetryExponential<>(
        source, maxRetries, initialDelay, maxDelay, unit));
}""",
        reference_summary="""
Creates an Observable that retries on error with exponential backoff delay.
@param source the source Observable to retry
@param maxRetries maximum number of retry attempts
@param initialDelay initial delay before first retry
@param maxDelay maximum delay between retries
@param unit time unit for delays
@return Observable with retry logic""",
        language="java",
        complexity=4
    ),

    CodeSample(
        code="""
@CheckReturnValue
@NonNull
@SchedulerSupport(SchedulerSupport.CUSTOM)
public static <T> Observable<T> throttleWithTimeout(
        Observable<T> source,
        long timeout,
        TimeUnit unit,
        Scheduler scheduler) {
    ObjectHelper.requireNonNull(source, "source is null");
    ObjectHelper.requireNonNull(unit, "unit is null");
    ObjectHelper.requireNonNull(scheduler, "scheduler is null");
    
    return RxJavaPlugins.onAssembly(new ObservableThrottleTimeout<>(
        source, timeout, unit, scheduler));
}""",
        reference_summary="""
Creates an Observable that throttles items based on a timeout window.
@param source the source Observable to throttle
@param timeout the timeout duration
@param unit the time unit for timeout
@param scheduler the Scheduler to use for timing
@return Observable emitting throttled items""",
        language="java",
        complexity=3
    ),

    CodeSample(
        code="""
@CheckReturnValue
@NonNull
@SchedulerSupport(SchedulerSupport.NONE)
public static <T, R> Observable<R> zipWith(
        Observable<T> first,
        Observable<? extends T> second,
        BiFunction<? super T, ? super T, ? extends R> zipper) {
    ObjectHelper.requireNonNull(first, "first is null");
    ObjectHelper.requireNonNull(second, "second is null");
    ObjectHelper.requireNonNull(zipper, "zipper is null");
    
    return RxJavaPlugins.onAssembly(new ObservableZipWith<>(
        first, second, zipper));
}""",
        reference_summary="""
Combines items from two Observables using a zipper function.
@param first the first source Observable
@param second the second source Observable
@param zipper function that combines items
@return Observable emitting combined items""",
        language="java",
        complexity=3
    ),

    CodeSample(
        code="""
@CheckReturnValue
@NonNull
@SchedulerSupport(SchedulerSupport.COMPUTATION)
public static <T> Observable<T> sampleWithFrequency(
        Observable<T> source,
        long frequency,
        TimeUnit unit,
        boolean emitLast) {
    ObjectHelper.requireNonNull(source, "source is null");
    ObjectHelper.requirePositive(frequency, "frequency");
    ObjectHelper.requireNonNull(unit, "unit is null");
    
    return RxJavaPlugins.onAssembly(new ObservableSampleFrequency<>(
        source, frequency, unit, Schedulers.computation(), emitLast));
}""",
        reference_summary="""
Creates an Observable that samples items with a fixed frequency.
@param source the source Observable to sample
@param frequency the sampling frequency
@param unit the time unit for frequency
@param emitLast whether to emit the last value on completion
@return Observable emitting sampled items""",
        language="java",
        complexity=3
    ),

    CodeSample(
        code="""
@CheckReturnValue
@NonNull
@SchedulerSupport(SchedulerSupport.NONE)
public static <T> Observable<T> mergeOrdered(List<ObservableSource<? extends T>> sources,
        Comparator<? super T> comparator) {
    ObjectHelper.requireNonNull(sources, "sources is null");
    ObjectHelper.requireNonNull(comparator, "comparator is null");
    
    return RxJavaPlugins.onAssembly(new ObservableMergeOrdered<T>(sources, comparator));
}""",
        reference_summary="""
Merges multiple ObservableSources into a single Observable that emits items in sorted order.
@param sources list of source Observables to merge
@param comparator the comparator to determine emission order
@return Observable that emits all items from all sources in sorted order""",
        language="java",
        complexity=4
    ),
    
    CodeSample(
        code="""
@CheckReturnValue
@NonNull
@SchedulerSupport(SchedulerSupport.NONE)
public final <R> Observable<R> flatMapDelayError(
        Function<? super T, ? extends ObservableSource<? extends R>> mapper,
        boolean delayErrors,
        int maxConcurrency) {
    ObjectHelper.requireNonNull(mapper, "mapper is null");
    ObjectHelper.validatePositive(maxConcurrency, "maxConcurrency");
    
    return RxJavaPlugins.onAssembly(new ObservableFlatMap<T, R>(
        this, mapper, delayErrors, maxConcurrency, bufferSize()));
}""",
        reference_summary="""
Transforms items emitted by Observable into ObservableSources, then flattens emissions with error handling.
@param mapper the function that transforms items into ObservableSources
@param delayErrors whether to delay error propagation until all sources terminate
@param maxConcurrency maximum number of inner subscriptions at a time
@return Observable that emits items from all transformed sources""",
        language="java",
        complexity=4
    ),
    
    CodeSample(
        code="""
protected final void fastPathOrderedEmit(T value, boolean delayError, 
        DisposableContainer disposable) {
    final Observer<? super T> observer = downstream;
    final SimpleQueue<T> queue = this.queue;
    
    if (wip.get() == 0 && wip.compareAndSet(0, 1)) {
        if (queue.isEmpty()) {
            observer.onNext(value);
            if (leave(-1) == 0) {
                return;
            }
        } else {
            queue.offer(value);
        }
    } else {
        queue.offer(value);
        if (!enter()) {
            return;
        }
    }
    drainLoop(queue, observer, delayError, disposable);
}""",
        reference_summary="""
Emits values in order through fast-path optimization with queue management.
@param value the value to emit or enqueue
@param delayError whether to delay error propagation
@param disposable container for cleanup resources
Key operations: Work-in-progress tracking, queue management, drain loop execution""",
        language="java",
        complexity=5
    ),
    
    CodeSample(
        code="""
@CheckReturnValue
@NonNull
@SchedulerSupport(SchedulerSupport.NONE)
public static <T> Observable<T> bufferUntil(Observable<T> source,
        Predicate<? super T> boundaryPredicate) {
    ObjectHelper.requireNonNull(source, "source is null");
    ObjectHelper.requireNonNull(boundaryPredicate, "boundaryPredicate is null");
    
    return RxJavaPlugins.onAssembly(new ObservableBuffer<T>(
        source, boundaryPredicate, 16, ArrayList::new));
}""",
        reference_summary="""
Creates Observable that buffers items until predicate becomes true, then emits buffer.
@param source the source Observable to buffer items from
@param boundaryPredicate predicate function to determine buffer boundary
@return Observable emitting Lists of buffered items""",
        language="java",
        complexity=3
    ),
    CodeSample(
        code="""
@Override
public void handleEvent(AsyncEvent event, long timeoutInMilliseconds) {
    if (event == null || timeoutInMilliseconds < 0) {
        throw new IllegalArgumentException("Invalid event or timeout");
    }
    
    final Observer<? super E> observer = downstream;
    final Queue<E> queue = eventQueue;
    
    if (wip.get() == 0 && wip.compareAndSet(0, 1)) {
        if (queue.isEmpty()) {
            observer.onNext(event);
            if (leave(-1) == 0) {
                return;
            }
        } else {
            queue.offer(event);
        }
    } else {
        queue.offer(event);
        if (!enter()) {
            return;
        }
    }
    drainQueue(queue, observer);
}""",
        reference_summary="Handles asynchronous events with queue management and timeout.\n@param event the event to process\n@param timeoutInMilliseconds maximum time to wait for processing",
        language="java",
        complexity=4
    ),
    
    CodeSample(
        code="""
@CheckReturnValue
@NonNull
@SchedulerSupport(SchedulerSupport.NONE)
public static <T> Observable<T> mergeDelayError(Iterable<? extends ObservableSource<? extends T>> sources) {
    ObjectHelper.requireNonNull(sources, "sources is null");
    return RxJavaPlugins.onAssembly(new ObservableMergeDelayError<>(null, sources, true, bufferSize()));
}""",
        reference_summary="Merges multiple ObservableSources and delays error handling until all sources terminate.\n@param sources the Iterable of ObservableSources\n@return Observable that merges all source emissions",
        language="java",
        complexity=3
    ),
    
    CodeSample(
        code="""
protected final void accept(Observer<? super T> observer, T value) {
    if (!disposed) {
        observer.onNext(value);
    }
}""",
        reference_summary="Safely delivers value to observer if not disposed.\n@param observer the target observer\n@param value the value to emit",
        language="java",
        complexity=2
    ),
    
    CodeSample(
        code="""
@SuppressWarnings({"unchecked", "rawtypes"})
public void drain(Queue<T> queue, Observer<? super T> observer, boolean delayError) {
    if (disposed) {
        queue.clear();
        return;
    }
    
    while (!disposed) {
        if (delayError && errors != null) {
            if (queue.isEmpty()) {
                Throwable ex = errors;
                if (ex != null) {
                    observer.onError(ex);
                } else {
                    observer.onComplete();
                }
                return;
            }
        }
        
        T v = queue.poll();
        if (v == null) {
            break;
        }
        
        observer.onNext(v);
    }
}""",
        reference_summary="Drains queue items to observer with error handling.\n@param queue the source queue\n@param observer the target observer\n@param delayError if true, errors are delayed until queue is empty",
        language="java",
        complexity=4
    ),
    
    CodeSample(
        code="""
public static <T> Observable<T> fromIterable(Iterable<? extends T> source) {
    ObjectHelper.requireNonNull(source, "source is null");
    return RxJavaPlugins.onAssembly(new ObservableFromIterable<>(source));
}""",
        reference_summary="Creates Observable from Iterable source.\n@param source the Iterable to convert\n@return Observable emitting Iterable elements",
        language="java",
        complexity=2
    ),
    
    CodeSample(
        code="""
@Override
public void subscribe(Observer<? super T> observer) {
    ObjectHelper.requireNonNull(observer, "observer is null");
    try {
        observer = RxJavaPlugins.onSubscribe(this, observer);
        subscribeActual(observer);
    } catch (NullPointerException e) {
        throw e;
    } catch (Throwable e) {
        Exceptions.throwIfFatal(e);
        RxJavaPlugins.onError(e);
        NullPointerException npe = new NullPointerException("Actually not, but can't throw other exceptions due to RS");
        npe.initCause(e);
        throw npe;
    }
}""",
        reference_summary="Safely subscribes observer to this Observable.\n@param observer the observer to subscribe\nHandles plugin callbacks and error scenarios",
        language="java",
        complexity=3
    ),
    
    CodeSample(
        code="""
@CheckReturnValue
@SchedulerSupport(SchedulerSupport.NONE)
public final Observable<T> filter(Predicate<? super T> predicate) {
    ObjectHelper.requireNonNull(predicate, "predicate is null");
    return RxJavaPlugins.onAssembly(new ObservableFilter<>(this, predicate));
}""",
        reference_summary="Filters Observable items using provided predicate.\n@param predicate function to test each item\n@return Observable emitting only items passing predicate",
        language="java",
        complexity=2
    ),
    
    CodeSample(
        code="""
protected void subscribeActual(Observer<? super T> observer) {
    source.subscribe(new MapObserver<>(observer, transformer));
}""",
        reference_summary="Implements subscription logic for map operation.\n@param observer the downstream observer",
        language="java",
        complexity=2
    ),
    
    CodeSample(
        code="""
@Override
public void request(long n) {
    if (SubscriptionHelper.validate(n)) {
        BackpressureHelper.add(requested, n);
        drain();
    }
}""",
        reference_summary="Requests specified number of items and triggers drain.\n@param n number of items to request",
        language="java",
        complexity=2
    ),

    CodeSample(
        code="""
public final void cancel() {
    if (!cancelled) {
        cancelled = true;
        dispose();
    }
}""",
        reference_summary="Cancels subscription and performs cleanup.\nSets cancelled flag and disposes resources.",
        language="java",
        complexity=2
    ),
]

def get_examples_for_language(language: str, num_examples: int = 3) -> List[CodeSample]:
    """Get relevant training examples for language"""
    if language.lower() == "python":
        examples = PYTHON_EXAMPLES
    elif language.lower() == "java":
        examples = JAVA_EXAMPLES
    else:
        return []
    
    examples = sorted(examples, key=lambda x: x.complexity)
    return examples[:num_examples]