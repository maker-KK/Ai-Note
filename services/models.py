from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field

class ActionItem(BaseModel):
    task: str = Field(description="동사로 끝나는 명확한 액션. 30자 내외")
    owner_name: Optional[str] = Field(default=None, description="담당자 이름")
    due_date: Optional[str] = Field(default=None, description="YYYY-MM-DD 형식의 기한")
    priority: Literal['높음', '중간', '낮음'] = Field(description="우선순위")
    description: str = Field(description="맥락·배경·구체 실행 방법. 80자 내외")

class MeetingMetaInfo(BaseModel):
    title: str = Field(description="최대 80자, 회의 주제를 명사형으로")
    date: str = Field(description="YYYY-MM-DD")
    duration_minutes: Optional[int] = Field(default=None, description="회의 시간(분)")
    meeting_type: Literal['정기', '스팟', '외부', '내부', '1:1'] = Field(description="회의 유형")
    project: Literal['영업1팀', 'OPENCLAW', '회의록자동화', '기타'] = Field(description="관련 프로젝트")
    participants: List[str] = Field(description="참석자 목록")
    one_line_summary: str = Field(description="한국어 한 문장, 100자 내외")
    decisions_text: str = Field(description="결정 사항들을 줄바꿈으로 나열. 없으면 빈 문자열")

class MetaInfo(BaseModel):
    low_confidence_sections: List[str] = Field(default_factory=list, description="Whisper 오인식 의심 구간")
    unclear_speakers: bool = Field(description="화자 구분이 불분명한 경우 true")
    recommended_status: Literal['완료', '재정리필요'] = Field(description="추천 상태")
    generation_notes: str = Field(description="생성 시 참고사항 또는 비고")

class SummaryResponse(BaseModel):
    meeting: MeetingMetaInfo
    page_body_markdown: str = Field(description="하단 페이지 본문 템플릿 규격을 따른 마크다운")
    action_items: List[ActionItem] = Field(default_factory=list)
    meta: MetaInfo
