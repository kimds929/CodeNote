---
name: python-code-guide
description: Python File 작성/수정/리팩토링(refactoring)시에 반드시 아래 내용을 준수하여 코드를 작성한다.
---

# skill:python-code-guide
## 0. 파일 구조
Python File은 가독성을 위해 아래의 구조를 따른다.

```
# Describtion
{File Description}

################################################################################################
# File Initiate
################################################################################################
# Library
{Library Import}
...

{Custom_Library Import}
...

# ----------------------------------------------------------------------------------------------
# Paths
{Path}
...

# ----------------------------------------------------------------------------------------------
# KEY
{KEY}
...

# Global Variables
{Global Variable}
...

################################################################################################
# Common Used Functions
################################################################################################

# {funciton name} : {1-line summary descriptions}
{common used function 1}
# ----------------------------------------------------------------------------------------------

# {funciton name} : {1-line summary descriptions}
{common used function 2}
# ----------------------------------------------------------------------------------------------
...

################################################################################################
# {Descriptions}
################################################################################################
# {funciton name} : {1-line summary descriptions}
# {funciton 1 for class 1}

# ----------------------------------------------------------------------------------------------
# {funciton name} : {1-line summary descriptions}
# {funciton 2 for class 1}
# ----------------------------------------------------------------------------------------------
...

# ----------------------------------------------------------------------------------------------
# {class name} : {1-line summary descriptions}
# {class 1}
...

################################################################################################
# {Descriptions}
################################################################################################
...

```

### PART 설명
 - `# Describtion` : Python File 전체의 요약내용 3줄이내, Max 5줄
 - `# File Initiate` : Library, Path, KEY, Global Variable이 위치
 - `# Common Used Functions` : 범용적으로 사용되는 function / class가 위치하는 곳
 - `# {Descriptions}` : 특정 기능들을 위한 코드 block
	- 같은 속성/역할을 가진 function들을 block으로 묶거나, 특정 class 내부에 사용되는 function과 함께 묶어 역할을 명확화 한다.
    - 관련 함수는 호출 흐름 또는 책임 단위에 따라 가까이 배치한다.
 - 해당하는 PART가 없을 경우에는 해당 PART는 구현하지 않는다.
 - 파일 구조를 맞추기 위해 불필요한 함수·클래스를 만들지 않는다.
 
```
# Bad: 설정값과 함수 내부 값이 섞여 있어 수정 위치를 찾기 어려움
import requests

def request_api() -> None:
    requests.get("https://api.example.com", timeout=30)


# Good: 파일 상단에서 설정 위치를 바로 확인 가능
import requests

API_BASE_URL = "https://api.example.com"
REQUEST_TIMEOUT_SECONDS = 30

def request_api() -> None:
    requests.get(API_BASE_URL, timeout=REQUEST_TIMEOUT_SECONDS)
```


## 1. 네이밍

**목적**  
이름만으로 역할·단위·범위를 파악하고, 호출부를 읽지 않아도 의도를 이해하게 한다.

### MUST
- 변수·함수는 `snake_case`, 클래스는 `PascalCase`, 상수·모듈 전역값은 `UPPER_SNAKE_CASE`를 사용한다.
- `path`, 전역 변수, 상수는 파일 상단의 import 바로 아래에 선언한다.
- 이름에 대상과 역할을 포함한다. Boolean은 `is_`, `has_`, `can_` 등으로 시작한다.

```python
# Bad
x = 10
flag = check(data)
p = Path("/tmp/output")

# Good
MAX_RETRY_COUNT = 3
OUTPUT_PATH = Path("/tmp/output")

invoice_count = 10
is_valid_request = validate_request(request_data)
```

### SHOULD
- 함수 이름은 동작을 나타내는 동사로 시작한다.
- 단위가 있는 값은 이름에 단위를 포함한다.
- 컬렉션은 복수형, 단일 객체는 단수형으로 작성한다.

```python
# Bad
timeout = 30
user = load_users()
rate = 0.15

# Good
request_timeout_seconds = 30
users = load_users()
discount_rate = 0.15
```

### AVOID
- `data`, `value`, `result`, `temp`, `util`처럼 역할이 불명확한 이름을 사용하지 않는다.
- 불필요한 축약어와 한 글자 변수명을 사용하지 않는다. 단, 짧은 범위의 `i`, `j`는 허용한다.
- 같은 이름을 다른 의미로 재사용하지 않는다.

```python
# Bad
def proc(d):
    return d["v"] * 1.1

# Good
def calculate_discounted_price(product: dict[str, float]) -> float:
    return product["price"] * 1.1
```

### Bad/Good 예시

```python
# Bad
class Manager:
    def run(self, x):
        ...


# Good
class MonthlySalesReportExporter:
    def export_report(self, report_month: str) -> Path:
        """지정 월의 매출 보고서를 파일로 저장한다."""
        ...
```

---

## 2. 함수(function), 클래스(class)

**목적**  
함수와 클래스가 하나의 명확한 책임만 가지게 하여 호출 관계를 쉽게 파악할 수 있도록 하고, 수정 범위와 테스트 범위를 줄인다.

### MUST
- 함수는 반복 사용, 독립적인 책임, **재사용 가능한 기능 단위(Packaging)**가 명확할 때만 분리한다. 단순한 순차 로직이나 한 번만 쓰이는 짧은 코드는 불필요하게 함수화하지 않고 inline으로 유지한다.
- 클래스는 상태와 동작을 함께 관리할 필요가 있거나, 관련 기능을 객체 단위로 재사용·확장해야 할 때만 구현한다. 단순 데이터 전달에는 dataclass를 우선 검토하고, 단일 기능 묶음을 위해 불필요한 클래스를 만들지 않는다.
- 함수와 클래스는 하나의 핵심 책임만 가진다.
- 공개 함수·클래스 이름만으로 수행 기능을 알 수 있어야 한다.
- 함수와 class를 사용할 때에는 arugment명을 생략하지 말고 반드시 표기하여 어떤 argument인지 인식되도록 한다.
- 반복되는 의미 있는 로직은 함수로 분리하되, 호출이 더 복잡해지면 분리하지 않는다.

```python
# Bad: 단순 순차 로직을 불필요하게 여러 함수로 분리
def export_report(records: list[SalesRecord]) -> str:
    total_amount = _calculate_total(records)
    return _format_total(total_amount)

def _calculate_total(records: list[SalesRecord]) -> int:
    return sum(record.amount for record in records)

def _format_total(total_amount: int) -> str:
    return f"총 매출: {total_amount:,}원"


# Good: 한 곳에서만 사용되는 단순 로직은 inline 유지
def export_report(records: list[SalesRecord]) -> str:
    """매출 합계 보고서 문자열을 생성한다."""
    total_amount = sum(record.amount for record in records)
    return f"총 매출: {total_amount:,}원"
```

```python
# Bad: argument 의미를 호출부에서 알기 어려움
user_service.create_user("kim", "kim@example.com")

# Good: argument 이름으로 값의 의미를 즉시 파악 가능
user_service.create_user(name="kim", email="kim@example.com")
```

### SHOULD
- 한 함수는 가능하다면 한 화면에서 읽을 수 있는 크기로 유지한다.(억지로 한 화면으로 나누지 말고 의미있는 단계별 함수로 분리가 가능할때 분리한다.)
- 클래스는 관련 상태와 동작을 함께 관리할 때만 사용한다.
- helper 함수·클래스는 필요한 경우에만 만들고, 지원 기능이 드러나는 이름을 사용한다.
- 호출 흐름은 모듈 구조와 함수 이름으로 표현하고, 장황한 주석에 의존하지 않는다.
- 클래스의 private method를 모듈 수준 helper 함수로 분리하지 않는다.

```python
# Good: 검증 로직이 여러 흐름에서 반복되어 독립 함수로 분리
def validate_email_address(email: str) -> None:
    """이메일 주소 형식을 검증한다."""
    if "@" not in email:
        raise ValueError(f"유효하지 않은 이메일 주소: {email}")


def create_user(email: str, name: str) -> User:
    """검증된 사용자 정보를 저장한다."""
    validate_email_address(email)
    return User(email=email, name=name)
```

```python
# Bad: 클래스 전용 로직이 외부 함수로 흩어져 있음
def _validate_order_items(order: Order) -> None:
    ...

class OrderService:
    def place_order(self, order: Order) -> None:
        _validate_order_items(order)


# Good: 해당 클래스의 책임이면 private method로 관리
class OrderService:
    """주문 등록을 처리한다."""

    def place_order(self, order: Order) -> None:
        self._validate_order_items(order)

    def _validate_order_items(self, order: Order) -> None:
        ...
```

### AVOID
- 깊은 중첩과 불필요한 helper 호출을 피한다. 긴 조건식은 의미 단위로 줄바꿈하며, 조건을 보조변수로 분리할지는 「중간변수 사용」 규칙에 따라 판단한다.
- 단순 로직을 위해 과도한 클래스·인터페이스·추상 계층을 만들지 않는다.
- 모든 기능을 하나의 Manager, Service, Utils 클래스에 넣지 않는다.

```python
# Bad
def get_status(user: User) -> str:
    if user:
        if user.is_active:
            if user.last_login_at:
                return "active"
    return "inactive"

# Good
def get_user_status(user: User | None) -> str:
    if not user or not user.is_active or not user.last_login_at:
        return "inactive"
    return "active"
```

```python
# Bad
class StringHelper:
    def process(self, value: str) -> str:
        return value.strip().lower()


# Good
def normalize_email_address(email: str) -> str:
    """이메일 주소의 공백을 제거하고 소문자로 정규화한다."""
    return email.strip().lower()
```

### Bad/Good 예시

```python
# Bad: 상태가 없는 단일 기능을 위해 불필요한 클래스 생성
class OrderProcessor:
    def process(self, order: Order) -> int:
        if not order.items:
            raise ValueError("주문 항목이 없습니다.")

        return sum(item.price * item.quantity for item in order.items)


# Good: 상태가 없는 단일 계산은 함수로 작성
def calculate_order_total_amount(order: Order) -> int:
    """주문 항목의 총 결제 금액을 계산한다.

    Raises:
        ValueError: 주문 항목이 없을 때.
    """
    if not order.items:
        raise ValueError("주문 항목이 없습니다.")

    return sum(item.price * item.quantity for item in order.items)
```

---

## 3. 타입 힌트

**목적**  
입력값·반환값·데이터 구조를 코드에서 바로 확인하고, 정적 분석으로 오류를 줄인다.

### MUST
- 공개 함수와 메서드에는 매개변수와 반환값 타입 힌트를 작성한다.
- 반환값이 없는 함수는 `-> None`을 명시한다.
- 복잡한 입력·반환값은 의미가 명확한 `dataclass` 또는 `TypedDict`로 정의한다.

```python
# Bad
def calculate_total(items):
    return sum(item["price"] for item in items)


# Good
from typing import TypedDict

class CartItem(TypedDict):
    product_id: str
    price: int

def calculate_total(items: list[CartItem]) -> int:
    return sum(item["price"] for item in items)
```

### SHOULD
- 선택 가능한 값은 `Literal`, 열거형 값은 `Enum`, 선택적 값은 `T | None`을 사용한다.
- 외부 입력은 좁은 타입으로 변환한 뒤 내부 로직에 전달한다.
- 단순 데이터 묶음은 dataclass(frozen=True)를 우선 사용한다.

```python
# Bad
def get_discount(rate):
    return rate * 100

# Good
def get_discount_percent(rate: float) -> float:
    return rate * 100
```

```python
# Good
from dataclasses import dataclass

@dataclass(frozen=True)
class DatabaseConfig:
    host: str
    port: int
    use_ssl: bool
```

### AVOID
- 타입을 알 수 없다는 이유로 Any를 기본값처럼 사용하지 않는다.
- 타입 힌트와 실제 반환 데이터의 구조가 다르지 않게 한다.
- 의미 없는 `dict`, `list`, `tuple` 반환으로 복잡한 구조를 전달하지 않는다.

```python
# Bad
def load_user() -> Any:
    return {"id": "u001", "name": "Kim"}

# Good
@dataclass(frozen=True)
class User:
    user_id: str
    name: str

def load_user() -> User:
    return User(user_id="u001", name="Kim")
```

### Bad/Good 예시

```python
# Bad
def parse_config(config: dict) -> dict:
    return {"host": config["host"], "port": config["port"]}

# Good
@dataclass(frozen=True)
class DatabaseConfig:
    host: str
    port: int

def parse_database_config(config: dict[str, str]) -> DatabaseConfig:
    return DatabaseConfig(host=config["host"], port=int(config["port"]))
```

---

## 4. 주석·Docstring

**목적**  
코드만으로 알기 어려운 의도, 입력 조건, 반환값, 예외를 짧고 정확하게 전달한다.

### MUST
- 공개 함수·클래스에는 Docstring을 작성한다.
- Docstring에는 입력값, 반환값, 발생 가능한 예외를 설명한다.
- 단위·범위·기본값 등 호출에 필요한 조건을 명시한다.

```python
# Bad
def convert_temperature(value: float) -> float:
    """온도 변환."""
    return value * 1.8 + 32

# Good
def celsius_to_fahrenheit(celsius: float) -> float:
    """섭씨 온도를 화씨로 변환한다.

    Args:
        celsius: 섭씨 온도.

    Returns:
        변환된 화씨 온도.
    """
    return celsius * 1.8 + 32
```

### SHOULD
- Docstring은 구현 세부사항보다 호출자가 알아야 할 정보를 중심으로 작성한다.
- 주석은 “무엇을 하는가”보다 “왜 이렇게 하는가”를 설명한다.
- 주석은 코드 변경 시 함께 갱신한다.
- 복잡한 알고리즘, 외부 시스템 제약, 업무 규칙에만 짧은 주석을 작성한다.

```python
# Bad
# 주문 상태를 확인한다.
if order.status == "PAID":
    ...

# Good
# 결제 완료 후 10분간 취소 요청을 허용한다.
if order.status == "PAID" and elapsed_minutes <= 10:
    ...
```

### AVOID
- 코드 내용을 그대로 반복하는 주석을 작성하지 않는다.
- 오래된 주석, 긴 호출 흐름 설명, 주석으로 보완해야 하는 모호한 이름을 방치하지 않는다.
- 굳이 주석이 필요없는 간단한 코드에까지 억지로 주석을 추가하지 않는다.

```python
# Bad
# count에 1을 더한다.
count += 1

# Good
retry_count += 1
```

### Bad/Good 예시

```python
# Bad
def read_file(path):
    ...

# Good
def read_utf8_text(file_path: Path) -> str:
    """UTF-8 텍스트 파일을 읽는다.

    Args:
        file_path: 읽을 파일 경로.

    Returns:
        파일 전체 텍스트.

    Raises:
        FileNotFoundError: 파일이 없을 때.
        UnicodeDecodeError: UTF-8 형식이 아닐 때.
    """
    return file_path.read_text(encoding="utf-8")
```

---

## 5. 예외 처리

**목적**  
예상 가능한 실패를 명확히 처리하고, 오류 원인과 복구 방법을 호출자에게 전달한다.

### MUST
- 처리 가능한 예외만 구체적으로 잡는다.
- 예외 메시지에는 실패한 대상과 원인을 포함한다.
- 원본 예외를 감쌀 때는 `raise ... from error`로 원인을 보존한다.
- 복구할 수 없는 예외는 숨기지 말고 상위 호출자에게 전달한다.

```python
# Bad
try:
    config = json.loads(text)
except Exception:
    return {}

# Good
try:
    config = json.loads(text)
except json.JSONDecodeError as error:
    raise ValueError("설정 파일의 JSON 형식이 올바르지 않습니다.") from error
```

### SHOULD
- 입력 검증 실패에는 ValueError, 존재하지 않는 리소스에는 전용 예외를 사용한다.
- 도메인별 오류 처리가 필요하면 의미 있는 사용자 정의 예외를 사용한다.
- 예외를 처리할 수 있는 계층에서만 try 블록을 사용한다.

```python
# Bad
raise Exception("not found")

# Good
class UserNotFoundError(Exception):
    """사용자를 찾을 수 없을 때 발생한다."""

raise UserNotFoundError(f"사용자를 찾을 수 없습니다: {user_id}")
```

### AVOID
- except Exception:으로 모든 오류를 무조건 삼키지 않는다.
- except: pass로 실패를 숨기지 않는다.
- 정상 제어 흐름을 예외로 구현하지 않는다.
- 예외를 반환값과 혼합하여 호출자가 상태를 추측하게 만들지 않는다.

```python
# Bad
try:
    return users[user_id]
except KeyError:
    return None

# Good
return users.get(user_id)
```

### Bad/Good 예시

```python
# Bad
def load_config(path: Path) -> dict[str, str]:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}

# Good
def load_config(file_path: Path) -> dict[str, str]:
    """JSON 설정 파일을 읽는다.

    Raises:
        FileNotFoundError: 설정 파일이 없을 때.
        ValueError: JSON 형식이 올바르지 않을 때.
    """
    try:
        return json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"잘못된 JSON 설정 파일: {file_path}") from error
```

---

## 6. 로깅
로깅이 필요한 경우에 해당 원칙을 적용한다.

**목적**  
운영 환경에서 실행 흐름과 오류 원인을 추적하되, 민감 정보와 불필요한 출력은 남기지 않는다.

### MUST
- `print()` 대신 표준 `logging` 모듈을 사용한다.
- 모듈별 logger는 `logging.getLogger(__name__)`으로 생성한다.
- 예외 발생 시 필요한 문맥 정보와 함께 로그를 남긴다.
- 오류 로그에는 작업명, 주요 식별자, 예외 정보를 포함한다.

```python
# Bad
print(f"주문 처리 실패: {order_id}")

# Good
logger.error("주문 처리 실패: order_id=%s", order_id)
```

### SHOULD
- DEBUG, INFO, WARNING, ERROR, CRITICAL을 상황에 맞게 구분한다.
- 문자열 보간보다 logging의 인자 전달 방식을 사용한다.
- 비밀번호, 토큰, 개인정보 등 민감정보는 기록하지 않는다.
- 정상 흐름은 `INFO`, 상세 진단은 `DEBUG`, 복구 가능한 문제는 `WARNING`, 실패는 `ERROR`를 사용한다.
- 예외 traceback이 필요하면 `logger.exception()`을 사용한다.

```python
# Good
logger.info("사용자 로그인 성공: user_id=%s", user_id)
logger.debug("API 요청 시작: request_id=%s", request_id)
```

### AVOID
- 비밀번호, 토큰, 주민번호, 개인식별정보(PII) 등 민감 정보를 로그에 남기지 않는다.
- 문자열 포매팅을 위해 f-string을 사용하지 않는다. Logging의 지연 포매팅을 사용한다.
- 동일한 예외를 여러 계층에서 반복 기록하지 않는다.
- 로그만 남기고 예외를 삼키지 않는다.

```python
# Bad
logger.info(f"사용자 로그인: email={email}, token={token}")

# Good
logger.info("사용자 로그인: user_id=%s", user_id)
```

### Bad/Good 예시

```python
# Bad
def connect() -> None:
    print("연결 시작")
    ...

# Good
logger = logging.getLogger(__name__)

def connect_database() -> None:
    logger.info("데이터베이스 연결 시작")
    ...
```

---

## 7. 설정값 관리

**목적**  
환경별로 달라지는 값을 코드와 분리하고, 변경 위치와 기본값을 명확히 한다.

### MUST
- URL, 경로, 시간 제한, 재시도 횟수, 인증 정보 등 설정값을 함수 내부에 하드코딩하지 않는다.
- 모듈 전역 상수와 경로는 파일 최상단(Library Import 이후)에 선언한다.
- 환경 변수는 시작 시점에 읽고 검증한다.
- 비밀번호, API Key, 토큰은 코드에 하드코딩하지 않는다.
- 환경변수, 설정 파일, CLI 인자 등 외부 입력으로 설정값을 주입한다.


```python
# Bad
def request_api() -> None:
    requests.get("https://api.example.com", timeout=30)

# Good
API_BASE_URL = "https://api.example.com"
REQUEST_TIMEOUT_SECONDS = 30

def request_api() -> None:
    requests.get(API_BASE_URL, timeout=REQUEST_TIMEOUT_SECONDS)
```

### SHOULD
- 관련 설정은 `dataclass`로 묶어 전달한다.
- 기본값은 안전하고 명확한 경우에만 제공한다.

```python
# Bad
def run() -> None:
    port = int(os.getenv("PORT", "8080"))

# Good
@dataclass(frozen=True)
class ServerConfig:
    port: int
    debug: bool

def load_server_config() -> ServerConfig:
    return ServerConfig(
        port=int(os.environ["PORT"]),
        debug=os.getenv("DEBUG", "false").lower() == "true",
    )
```

### AVOID
- 매직 넘버와 문자열 리터럴을 여러 위치에 반복하지 않는다.
- 비밀번호, API Key, Token을 소스 코드에 작성하지 않는다.
- 함수 내부에 환경별 설정값을 직접 작성하지 않는다.
- 설정값을 여러 모듈에 분산하지 않는다.

```python
# Bad
API_KEY = "secret-key"
if retry_count < 3:
    ...

# Good
MAX_RETRY_COUNT = 3
api_key = os.environ["API_KEY"]

if retry_count < MAX_RETRY_COUNT:
    ...
```

### Bad/Good 예시

```python
# Bad
def export_report() -> Path:
    return Path("/tmp/report.csv")

# Good
DEFAULT_REPORT_PATH = Path("/tmp/report.csv")

def export_report(output_path: Path = DEFAULT_REPORT_PATH) -> Path:
    """보고서를 지정 경로에 저장한다."""
    ...
```

---

## 8. 코드 포맷팅

**목적**  
코드 스타일 논쟁을 줄이고, 모든 파일을 일관된 형식으로 유지한다.

### MUST
- PEP 8을 기본으로 하며, import는 파일 상단에 배치한다.
- import 순서는 표준 라이브러리, 외부 패키지, 내부 모듈 순으로 구분한다.
- 커밋 전 `ruff`, `mypy`를 실행한다.

```python
# Bad
import requests
import os
from app.models import User

# Good
import os

import requests

from app.models import User
```

### SHOULD
- `ruff`로 미사용 import, 복잡도, 잘못된 문법 패턴을 점검하고, 자동 수정 가능한 항목은 수정한다.
- `mypy`로 타입 오류를 점검한다.
- 짧은 표현식은 가능한 범위에서 같은 줄에 작성하고, 긴 표현식은 의미 단위로 줄바꿈한다. 중간변수 생성 여부는 「중간변수 사용」 규칙에 따라 판단한다.
- 조건문·반복문은 계층 구조가 드러나게 여러 줄로 작성한다. 함수 호출 인자는 좌표·크기·스타일 등 의미 단위로 묶어 가능한 범위에서 inline으로 유지한다.
- 일반 문자열 조합에는 f-string을 적극 활용해 변수와 문장의 관계를 명확히 한다. 단, logging에서는 %s 지연 포매팅을 사용한다.

```python
# Bad: 과도한 줄바꿈으로 가독성이 떨어짐
fail_values = group_df.loc[
            group_df['SDD_Result'].eq('fail'),
            date_column
        ]
        
counts, _ = np.histogram(
            values_num,
            bins=bins_num
        )
        
rect = Rectangle(
                xy=(x, y),
                width=width,
                height=fail_count,
                facecolor='none',
                edgecolor='red',
                linewidth=2.0,
                zorder=10
            )

# Good: 사람이 이해할 수 있는 적당한 수준의 inline유지, 의미단위, 유사단위로 관련 인자들에 대해서 inline을 유지.
fail_values = group_df.loc[group_df['SDD_Result'].eq('fail'), date_column]

counts, _ = np.histogram(values_num, bins=bins_num)
        
rect = Rectangle(xy=(x, y), 
        width=width, height=fail_count,
        facecolor='none', edgecolor='red', linewidth=2.0, zorder=10)
```

```python
# Bad
message = "사용자 " + user_name + "의 주문 번호는 " + str(order_id) + "입니다."

# Good: f-string
message = f"사용자 {user_name}의 주문 번호는 {order_id}입니다."
```


### 중간변수 사용

이 규칙은 중간변수의 생성 여부를 판단하는 기준이다. 필요한 입력 매개변수, 설정 상수, 타입 정의 및 반환 자료구조의 이름은 유지한다.

#### 기본 원칙

- 단순 비교, 짧은 논리 조합, 간단한 산술식은 사용하는 위치에 직접 작성한다.
- 조건식에도 같은 원칙을 적용한다. 단순 비교나 짧은 논리 조합에 이름을 붙이는 보조변수는 만들지 않는다.
- 짧은 식이 반복되거나 코드가 길어진다는 이유만으로 중간변수를 추가하지 않는다. 긴 표현식은 먼저 의미 단위로 줄바꿈한다.
- 단순한 변수·속성·인덱스·키 접근 결과를 별칭 변수로 옮기지 않는다. 같은 접근을 여러 번 사용한다는 이유만으로 별칭을 만들지 않는다.

#### 별도 변수를 허용하는 경우

- 실제로 비용이 큰 연산의 결과를 재사용하여 중복 계산을 줄이는 경우.
- 인라인했을 때 중첩이나 데이터 흐름의 추적이 어려워지는 복잡한 계산을 의미 있는 단계로 나누는 경우.
- 누적·갱신해야 하는 상태나 독립적인 계산 단계의 결과를 보관하는 경우.
- 평가 시점이나 부수효과를 제어하여 정확성을 유지해야 하는 경우.

짧은 식이 여러 곳에서 사용된다는 사실만으로 위 예외에 해당하지 않는다.
정확성·성능을 위해 필요한 변수는 인라인 기본 원칙보다 우선한다.

#### 완료 전 검토
- 검토는 가능한 sub-agent를 이용해 독립적인 agent가 검토한다.
- 각 중간변수가 위의 구체적인 이점 중 무엇을 제공하는지 검토한다.
- 단순 비교·짧은 논리 조합·간단한 산술식에 이름만 붙인 변수는 사용 위치에 직접 작성한다.
- 한 번만 반환값이나 호출 인자에 전달되는 단순 산술·조건식은 독립적인 계산 단계로 보지 않고, 사용 위치에 직접 작성한다.
- 변수 개수를 줄이는 과정에서 가독성, 정확성 또는 성능을 떨어뜨리지 않는다.

### AVOID
- 의미 없는 공백·들여쓰기·줄바꿈으로 수동 정렬하지 않는다.
- 한 줄에 여러 문장을 세미콜론으로 연결하지 않는다.
- 지나치게 긴 함수 체인, 깊은 중첩, 불필요한 빈 줄을 피한다.


```python
# Bad: 수동 포맷팅 및 한 줄 세미콜론
def get_user_name(user):  name = user["name"]; return name

# Good: PEP 8에 맞는 읽기 쉬운 형태
def get_user_name(user: dict[str, str]) -> str:
    return user["name"]
```

```python
# Bad: 지나치게 긴 함수 체인
report = load_data().filter(valid).sort_values("date").groupby("team").sum().reset_index()

# Good: 의미 있는 단계로 분리
valid_data = load_data().filter(valid)
sorted_data = valid_data.sort_values("date")
team_report = sorted_data.groupby("team").sum().reset_index()
```


### Bad/Good 예시

```bash
# 커밋 전 최소 점검
python -m ruff check . --fix
python -m mypy .
```


