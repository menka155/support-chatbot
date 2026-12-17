"""FAQ knowledge base and seeding script.

Run ``python seed_faqs.py`` to (re)write these entries into SQLite. Entries with
the same ``intent`` are overwritten. The app also auto-seeds if the table is empty.
Answers may use {company}, {email} and {phone} placeholders.
"""
from __future__ import annotations

from typing import Any, Dict, List

import database


def _faq(intent: str, topic: str, questions: List[str], answer: str) -> Dict[str, Any]:
    return {"intent": intent, "topic": topic, "questions": questions, "answer": answer}


FAQS: List[Dict[str, Any]] = [
    # ---- small talk (does not change the active topic) ----
    _faq("greeting", "smalltalk",
         ["Hi", "Hello", "Hey there", "Good morning", "Good evening", "Greetings"],
         "Hello! Welcome to {company} support. I can help with orders, shipping, "
         "refunds, payments and your account. What can I do for you?"),
    _faq("goodbye", "smalltalk",
         ["Bye", "Goodbye", "See you later", "That is all", "Nothing else, bye"],
         "Thanks for chatting with {company}. Have a great day!"),
    _faq("thanks", "smalltalk",
         ["Thanks", "Thank you", "Thanks a lot", "Thank you so much", "I appreciate it"],
         "You're welcome! Is there anything else I can help you with?"),

    # ---- orders ----
    _faq("order_track", "orders",
         ["Where is my order?", "How can I track my order?", "Track my package",
          "What is my order status?", "Where can I find my tracking number?",
          "Has my order shipped yet?"],
         "You can track your order from 'My Orders' in your account, or use the "
         "tracking link in your shipping confirmation email. Tracking updates may "
         "take up to 24 hours after dispatch."),
    _faq("order_cancel", "orders",
         ["How do I cancel my order?", "I want to cancel my purchase",
          "Cancel an order I just placed", "Can I stop my order before it ships?",
          "How to cancel an order"],
         "You can cancel an order from 'My Orders' as long as it has not shipped. "
         "Select the order and choose 'Cancel order'. If it already shipped, you "
         "can refuse delivery or return it once it arrives."),
    _faq("order_modify", "orders",
         ["Can I change the shipping address on my order?", "How do I edit my order?",
          "I ordered the wrong item, can I change it?", "Modify my order details",
          "Update delivery address after ordering"],
         "Orders can be edited within 1 hour of placing them, before they enter "
         "processing. Contact us at {email} with your order number right away and "
         "we'll update it if possible."),

    # ---- shipping ----
    _faq("shipping_time", "shipping",
         ["How long does shipping take?", "What is the delivery time?",
          "When will my order arrive?", "How many days does delivery take?",
          "Estimated delivery date"],
         "Standard shipping takes 3-7 business days and express shipping takes "
         "1-2 business days. Orders are processed within 1 business day."),
    _faq("shipping_cost", "shipping",
         ["How much does shipping cost?", "What is the delivery fee?",
          "Do you offer free shipping?", "Shipping charges", "Is shipping free?"],
         "Standard shipping is $4.99, and it's free on orders over $50. Express "
         "shipping is $12.99."),
    _faq("shipping_intl", "shipping",
         ["Do you ship internationally?", "Can you deliver to other countries?",
          "Overseas shipping options", "Do you ship abroad?"],
         "Yes, we ship to over 40 countries. International delivery takes 7-14 "
         "business days, and customs duties or taxes may apply at the destination."),

    # ---- refunds & returns ----
    _faq("refund_request", "refunds",
         ["How do I get a refund?", "I want my money back",
          "How can I request a refund?", "Return an item for a refund",
          "Start a return"],
         "To request a refund, open 'My Orders', choose the item, and click "
         "'Return / Refund'. Print the prepaid label, ship the item back, and "
         "we'll process your refund once it's received."),
    _faq("refund_timeline", "refunds",
         ["How long does a refund take?", "When will I receive my refund?",
          "Refund processing time", "How many days until I get my money back?",
          "How long until the refund reaches my account?"],
         "Refunds are issued within 3-5 business days after we receive your "
         "return. Your bank may need another 3-5 business days to show it on "
         "your statement."),
    _faq("refund_policy", "refunds",
         ["What is your refund policy?", "What is the return policy?",
          "Can I return an item?", "How many days do I have to return a product?",
          "Return window"],
         "You can return most items within 30 days of delivery if they are unused "
         "and in original packaging. Final-sale items and gift cards are not "
         "eligible."),
    _faq("cancel_refund", "refunds",
         ["Will I get a refund if I cancel my order?", "Refund for a cancelled order",
          "Do I get my money back after cancelling?",
          "Refund after order cancellation"],
         "Yes. If you cancel before the order ships, you're refunded in full to "
         "your original payment method within 3-5 business days."),

    # ---- payments ----
    _faq("payment_methods", "payments",
         ["What payment methods do you accept?", "Can I pay with a credit card?",
          "Do you accept PayPal?", "Is cash on delivery available?",
          "Which cards can I use?"],
         "We accept Visa, Mastercard, American Express, PayPal and Apple Pay. "
         "Cash on delivery is not available."),
    _faq("payment_failed", "payments",
         ["My payment failed", "Why was my card declined?",
          "I was charged twice", "Money was deducted but my order was not placed",
          "Payment error at checkout"],
         "Failed payments are usually caused by incorrect card details or bank "
         "limits. Please retry or use another method. If you were charged without "
         "an order confirmation, the hold normally disappears in 3-5 business "
         "days; contact {email} if it doesn't."),

    # ---- account ----
    _faq("password_reset", "account",
         ["I forgot my password", "How do I reset my password?",
          "I cannot log in to my account", "Change my password",
          "Login not working"],
         "Click 'Forgot password' on the login page and enter your email. We'll "
         "send a reset link that's valid for 30 minutes. Check your spam folder "
         "if it doesn't arrive."),
    _faq("account_create", "account",
         ["How do I create an account?", "Sign up for a new account",
          "Register on your website", "How to make an account"],
         "Click 'Sign up' at the top right, enter your email and a password, and "
         "confirm via the email we send you."),
    _faq("account_delete", "account",
         ["How do I delete my account?", "Close my account permanently",
          "Remove my personal data", "Deactivate my account"],
         "Go to Account Settings > Privacy > 'Delete account'. Deletion is "
         "permanent and removes your order history and saved details within 30 days."),

    # ---- products & promotions ----
    _faq("damaged_item", "products",
         ["I received a damaged item", "My product arrived broken",
          "The item is defective", "Wrong item delivered", "Product not working"],
         "I'm sorry about that! Please email photos of the item and packaging, "
         "plus your order number, to {email}. We'll send a replacement or refund "
         "at no cost to you."),
    _faq("warranty", "products",
         ["Do your products have a warranty?", "How long is the warranty?",
          "Warranty coverage details", "Is there a guarantee on products?"],
         "Electronics carry a 12-month warranty against manufacturing defects. "
         "Other products have a 90-day guarantee. Keep your order confirmation "
         "as proof of purchase."),
    _faq("promo_code", "promotions",
         ["How do I use a promo code?", "My discount code is not working",
          "Where do I enter a coupon?", "Do you have any discounts?"],
         "Enter your code in the 'Promo code' box at checkout and click Apply. "
         "Codes can't be combined and may have minimum spend or expiry dates."),

    # ---- support ----
    _faq("human_agent", "support",
         ["I want to talk to a human", "Speak to an agent",
          "How do I contact customer support?", "What is your support phone number?",
          "Email support"],
         "You can reach our team at {email} or {phone}. A live agent will pick "
         "up during support hours."),
    _faq("support_hours", "support",
         ["What are your support hours?", "When are you open?",
          "What are your working hours?", "Is support available on weekends?"],
         "Our support team is available Monday to Friday, 9:00-18:00, and "
         "Saturday 10:00-14:00 (local time). This chatbot is available 24/7."),
]


def ensure_seeded() -> None:
    """Create tables and seed default FAQs only if the FAQ table is empty."""
    database.init_db()
    if database.count_faqs() == 0:
        database.upsert_faqs(FAQS)


def main() -> None:
    """Create tables and (re)write all default FAQs to the database."""
    database.init_db()
    written = database.upsert_faqs(FAQS)
    print(f"Seeded {written} FAQ intents. Total in DB: {database.count_faqs()}")


if __name__ == "__main__":
    main()
