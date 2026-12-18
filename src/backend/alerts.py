"""Caregiver emergency alert dispatcher (Firebase Cloud Messaging & Twilio SMS)."""

from __future__ import annotations

import base64
import json
import os
from typing import Any
from urllib import parse, request

from backend.storage import BackendStore


class AlertDispatcher:
    """Dispatches FCM push notifications and Twilio SMS to registered caregivers."""

    def __init__(self, store: BackendStore) -> None:
        self.store = store
        self.fcm_server_key = os.environ.get("FCM_SERVER_KEY")
        self.twilio_sid = os.environ.get("TWILIO_ACCOUNT_SID")
        self.twilio_token = os.environ.get("TWILIO_AUTH_TOKEN")
        self.twilio_from = os.environ.get("TWILIO_FROM_NUMBER")

    def _send_fcm(self, token: str, title: str, body: str) -> tuple[str, str]:
        if not self.fcm_server_key:
            return "dry_run", "FCM_SERVER_KEY not configured"
        payload = json.dumps(
            {"to": token, "notification": {"title": title, "body": body}}
        ).encode("utf-8")
        req = request.Request(
            "https://fcm.googleapis.com/fcm/send",
            data=payload,
            headers={
                "Authorization": f"key={self.fcm_server_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=5) as resp:
                return "sent", f"HTTP {resp.status}"
        except Exception as exc:
            return "failed", str(exc)

    def _send_twilio_sms(self, to_phone: str, body: str) -> tuple[str, str]:
        if not (self.twilio_sid and self.twilio_token and self.twilio_from):
            return "dry_run", "Twilio credentials not configured"
        url = f"https://api.twilio.com/2010-04-01/Accounts/{self.twilio_sid}/Messages.json"
        data = parse.urlencode(
            {"To": to_phone, "From": self.twilio_from, "Body": body}
        ).encode("utf-8")
        auth = base64.b64encode(
            f"{self.twilio_sid}:{self.twilio_token}".encode()
        ).decode("ascii")
        req = request.Request(
            url,
            data=data,
            headers={
                "Authorization": f"Basic {auth}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=5) as resp:
                return "sent", f"HTTP {resp.status}"
        except Exception as exc:
            return "failed", str(exc)

    def dispatch_emergency(
        self, user_id: str, intent_class: str, confidence: float
    ) -> list[dict[str, Any]]:
        caregivers = self.store.list_caregivers(user_id)
        title = f"Emergency Alert: {intent_class}"
        body = (
            f"User '{user_id}' triggered '{intent_class}' "
            f"(confidence={confidence:.2f})."
        )
        results: list[dict[str, Any]] = []

        if not caregivers:
            self.store.log_alert(
                user_id=user_id,
                intent_class=intent_class,
                confidence=confidence,
                channel="none",
                status="skipped",
                detail="No caregivers registered",
            )
            return [
                {
                    "channel": "none",
                    "status": "skipped",
                    "detail": "No caregivers registered",
                }
            ]

        for cg in caregivers:
            if cg.get("fcm_token"):
                status, detail = self._send_fcm(cg["fcm_token"], title, body)
                self.store.log_alert(
                    user_id, intent_class, confidence, "fcm", status, detail
                )
                results.append({"channel": "fcm", "status": status, "detail": detail})
            if cg.get("phone"):
                status, detail = self._send_twilio_sms(cg["phone"], body)
                self.store.log_alert(
                    user_id, intent_class, confidence, "twilio_sms", status, detail
                )
                results.append(
                    {"channel": "twilio_sms", "status": status, "detail": detail}
                )
        return results
