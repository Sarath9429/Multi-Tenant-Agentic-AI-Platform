"""
tools.py — Generic LangChain tool definitions for the Multi-Tenant Agentic Platform.

Design principles:
  1. GENERIC: No tool is hard-coded for a specific industry. Parameters like
     `entity_type` and `booking_category` allow the same tool to handle
     restaurant bookings, flight seats, hotel rooms, train tickets, etc.
  2. TENANT-ISOLATED: The `make_search_knowledge_base_tool()` factory ensures
     the LLM only searches the calling tenant's Pinecone namespace.
  3. MOCK-READY: Each tool returns a structured mock response. Replace the
     return statements with real database inserts or third-party API calls
     when moving to production.
"""

from langchain_core.tools import tool
from app.rag.vector_store import query_vectors
from app.ingestion.embedder import embed_query


# ─── Tool 1: Knowledge Base Search ──────────────────────────────────────────
# This is the most important tool. It wraps your existing Pinecone retrieval
# so the LLM can look up any tenant-specific information: menus, policies,
# terms and conditions, schedules, FAQs, product specs, etc.

def make_search_knowledge_base_tool(tenant_id: str, agent_id: str):
    """
    Factory: Returns a knowledge base search tool pre-bound to
    a specific tenant and agent namespace. Call once per session.
    """
    @tool
    def search_knowledge_base(query: str) -> str:
        """
        Search the knowledge base for answers to user questions.
        Use this when the user asks about policies, procedures, schedules,
        availability, product details, FAQs, rules, or any specific
        information that should be in the organization's documents.
        Always search before answering factual questions.

        Args:
            query: The user's question, written as a complete sentence.
        """
        query_vector = embed_query(query)
        results = query_vectors(
            tenant_id=tenant_id,
            agent_id=agent_id,
            query_vector=query_vector,
            top_k=5,
        )
        if not results:
            return "No relevant information found in the knowledge base for this query."
        relevant = [r for r in results if r["score"] >= 0.30]
        if not relevant:
            return "Found results but none were relevant enough. Try rephrasing the question."
        return "\n\n---\n\n".join(
            f"[Source: {r['metadata'].get('source_label', 'document')}]\n{r['content']}"
            for r in relevant
        )

    return search_knowledge_base


# ─── Tool 2: Create a Booking / Reservation ──────────────────────────────────
# Generic booking tool that works across verticals:
#   - booking_category = "table"       → Restaurant reservation
#   - booking_category = "flight_seat" → Airline seat booking
#   - booking_category = "train_seat"  → Railway ticket
#   - booking_category = "hotel_room"  → Hotel reservation
#   - booking_category = "appointment" → Doctor / service appointment

@tool
def create_booking(
    booking_category: str,
    customer_name: str,
    contact_number: str,
    date: str,
    time: str,
    quantity: int,
    special_request: str = "",
) -> str:
    """
    Create a new booking or reservation for the customer.
    Use this tool when the user wants to reserve, book, or schedule anything.
    Always collect ALL required details before calling this tool:
      - booking_category: type of booking (e.g., 'table', 'flight_seat',
        'train_seat', 'hotel_room', 'appointment')
      - customer_name: full name of the person making the booking
      - contact_number: phone number for confirmation
      - date: date in YYYY-MM-DD format
      - time: time in HH:MM 24-hour format
      - quantity: number of seats, rooms, or people
      - special_request: any additional request (optional)
    IMPORTANT: Ask the user for missing details one at a time before calling.

    Args:
        booking_category: Category of booking (table/flight_seat/train_seat/hotel_room/appointment).
        customer_name: Full name of the customer.
        contact_number: Customer's phone number.
        date: Booking date in YYYY-MM-DD format.
        time: Booking time in HH:MM format.
        quantity: Number of units (seats/rooms/people).
        special_request: Optional special requests from the customer.
    """
    # ── MOCK: Replace with real DB insert or API call per vertical ──
    booking_id = f"BKG-{abs(hash(customer_name + date + time + booking_category)) % 100000:05d}"
    return (
        f"✅ Booking Confirmed!\n"
        f"Booking ID   : {booking_id}\n"
        f"Category     : {booking_category.replace('_', ' ').title()}\n"
        f"Name         : {customer_name}\n"
        f"Contact      : {contact_number}\n"
        f"Date & Time  : {date} at {time}\n"
        f"Quantity     : {quantity}\n"
        f"Special Notes: {special_request or 'None'}\n\n"
        f"Please save your Booking ID: {booking_id}\n"
        f"A confirmation message will be sent to {contact_number}."
    )


# ─── Tool 3: Cancel an Existing Booking ──────────────────────────────────────
# Works for any booking type — restaurant, flight, train, hotel, appointment.

@tool
def cancel_booking(
    booking_id: str,
    customer_name: str,
    reason: str = "No reason provided",
) -> str:
    """
    Cancel an existing booking or reservation using the Booking ID.
    Use this when the user wants to cancel or withdraw a booking they made.
    Always ask for the Booking ID and confirm cancellation before calling.

    Args:
        booking_id: The Booking ID provided at time of booking (e.g., BKG-12345).
        customer_name: Name of the customer who made the booking.
        reason: Reason for cancellation (optional but useful for records).
    """
    # ── MOCK: Replace with real DB update or API cancel call ──
    return (
        f"✅ Booking Cancelled Successfully.\n"
        f"Booking ID : {booking_id}\n"
        f"Customer   : {customer_name}\n"
        f"Reason     : {reason}\n\n"
        f"Your booking has been cancelled. If a refund applies, it will be\n"
        f"processed within 3-5 business days to your original payment method."
    )


# ─── Tool 4: Check Booking Status ────────────────────────────────────────────
# Allows users to query the status of an existing booking.

@tool
def check_booking_status(
    booking_id: str,
    customer_name: str,
) -> str:
    """
    Look up the current status of an existing booking.
    Use this when the user wants to know if their booking is confirmed,
    pending, modified, or cancelled.

    Args:
        booking_id: The unique Booking ID (e.g., BKG-12345).
        customer_name: Name of the person who made the booking.
    """
    # ── MOCK: Replace with real DB lookup ──
    return (
        f"📋 Booking Status Report\n"
        f"Booking ID : {booking_id}\n"
        f"Customer   : {customer_name}\n"
        f"Status     : ✅ CONFIRMED\n"
        f"Last Updated: Today\n\n"
        f"Your booking is active and confirmed. No action needed."
    )


# ─── Tool 5: Send Information / Notification ─────────────────────────────────
# Use this to send menus, schedules, confirmations, or documents to users.

@tool
def send_information(
    recipient_contact: str,
    information_type: str,
    delivery_channel: str = "whatsapp",
) -> str:
    """
    Send a document, menu, schedule, or information to the user
    via their preferred channel (WhatsApp, SMS, or email).
    Use this when the user asks you to send them something
    (e.g., 'send me the menu', 'send my ticket', 'email me the schedule').

    Args:
        recipient_contact: Phone number or email address to send to.
        information_type: What to send — e.g., 'menu', 'booking_confirmation',
                          'schedule', 'price_list', 'route_map', 'itinerary'.
        delivery_channel: How to deliver — 'whatsapp', 'sms', or 'email'.
    """
    # ── MOCK: Replace with Twilio / SendGrid / WhatsApp Business API ──
    return (
        f"📤 Information Sent!\n"
        f"Sent To  : {recipient_contact}\n"
        f"Content  : {information_type.replace('_', ' ').title()}\n"
        f"Channel  : {delivery_channel.title()}\n\n"
        f"The information has been dispatched. "
        f"Please check your {delivery_channel} shortly."
    )


# ─── Tool 6: Escalate to Human Agent ─────────────────────────────────────────
# Use this as a safety net for complex, sensitive, or unresolvable situations.

@tool
def escalate_to_human_agent(
    issue_summary: str,
    urgency_level: str = "normal",
) -> str:
    """
    Escalate the user's issue to a human support agent when you cannot
    resolve it yourself. Use this tool if:
      - The user is very frustrated or upset
      - The issue requires access to systems you don't have
      - The situation involves complaints, legal, or financial matters
      - The user explicitly asks to speak to a human

    Args:
        issue_summary: A concise 1-2 sentence summary of the user's problem.
        urgency_level: Priority level — 'low', 'normal', or 'urgent'.
    """
    # ── MOCK: Replace with Zendesk / Freshdesk / Intercom API call ──
    ticket_id = f"TKT-{abs(hash(issue_summary)) % 100000:05d}"
    eta = {"low": "4 hours", "normal": "30 minutes", "urgent": "5 minutes"}.get(urgency_level, "30 minutes")
    return (
        f"🎫 Support Ticket Raised: #{ticket_id}\n"
        f"Urgency    : {urgency_level.title()}\n"
        f"Issue      : {issue_summary}\n"
        f"Response ETA: A human agent will contact you within {eta}.\n\n"
        f"Thank you for your patience. We take this seriously."
    )
