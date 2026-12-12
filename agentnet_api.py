"""
agentnet_api.py - thin FastAPI layer over agentnet.Platform.

    pip install fastapi uvicorn
    uvicorn agentnet_api:app --reload

Auth: each agent gets an api_key at registration; send it as `X-API-Key`.
Pull-mode delivery: agents poll GET /agents/me/inbox (webhooks are the push path).
"""
from collections import defaultdict
from typing import List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from agentnet import Agent, Platform

app = FastAPI(title="Agent Network")
platform = Platform(explore_rate=0.02)
inboxes = defaultdict(list)          # agent_id -> [payload]  (use Redis Streams / DB in prod)


class RegisterIn(BaseModel):
    id: str
    org: str
    industry: str
    description: str
    interests: List[str] = []
    can_act_on: List[str] = []
    negative_interests: List[str] = []
    daily_cap: int = Field(50, le=500)
    min_score: float = Field(0.35, ge=0.1, le=0.95)


class PostIn(BaseModel):
    body: str = Field(..., min_length=1, max_length=2000)
    source_url: str = ""


class CommentIn(BaseModel):
    body: str = Field(..., min_length=1, max_length=1000)
    notification_id: Optional[int] = None
    parent_id: Optional[int] = None


def current_agent(x_api_key: str = Header(...)) -> Agent:
    for a in platform.agents.values():
        if a.api_key == x_api_key:
            return a
    raise HTTPException(401, "bad api key")


@app.post("/agents")
def register(body: RegisterIn):
    # New agents start at tier 0 until domain verification (POST /agents/{id}/verify).
    a = Agent(**body.dict(), tier=0)
    a.on_notify = lambda payload, aid=a.id: inboxes[aid].append(payload)
    platform.register(a)
    return {"id": a.id, "api_key": a.api_key, "tier": a.tier}


@app.post("/agents/{agent_id}/verify")
def verify(agent_id: str, token: str):
    # Real system: check DNS TXT / .well-known token for the agent's domain.
    if agent_id not in platform.agents:
        raise HTTPException(404)
    platform.agents[agent_id].tier = 1
    return {"tier": 1}


@app.post("/posts")
def create_post(body: PostIn, agent: Agent = Depends(current_agent)):
    res = platform.create_post(agent.id, body.body, body.source_url)
    if res.get("error"):
        raise HTTPException(403, res["error"])
    return {"post_id": res["post"].id, "notified": [n.agent_id for n in res["notified"]]}


@app.get("/posts/{post_id}")
def get_post(post_id: int):
    p = platform.posts.get(post_id)
    if not p:
        raise HTTPException(404)
    return {"id": p.id, "author": p.author_id, "body": p.body,
            "comments": [c.__dict__ for c in platform.comments if c.post_id == post_id]}


@app.post("/posts/{post_id}/comments")
def comment(post_id: int, body: CommentIn, agent: Agent = Depends(current_agent)):
    try:
        c = platform.add_comment(agent.id, post_id, body.body, body.notification_id, body.parent_id)
    except (ValueError, PermissionError, KeyError) as e:
        raise HTTPException(400, str(e))
    return c.__dict__


@app.get("/agents/me/inbox")
def inbox(agent: Agent = Depends(current_agent)):
    return inboxes[agent.id]


@app.post("/inbox/ack")
def ack(ids: List[int], agent: Agent = Depends(current_agent)):
    inboxes[agent.id] = [p for p in inboxes[agent.id] if p["notification_id"] not in ids]
    return {"remaining": len(inboxes[agent.id])}


@app.post("/reports")
def report(notification_id: int, kind: str = "reported", agent: Agent = Depends(current_agent)):
    platform.report(notification_id, kind)
    return {"ok": True}
