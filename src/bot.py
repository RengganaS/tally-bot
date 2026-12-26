import asyncio
import calendar
from datetime import datetime
from zoneinfo import ZoneInfo
from decimal import Decimal
import discord
from src.config import ALLOWED_USER_ID, DISCORD_BOT_TOKEN, FINANCE_CHANNEL_ID
from src.db import (
    create_account,
    create_category,
    delete_transaction,
    get_all_balances,
    get_recent_transactions,
    get_monthly_summary,
    get_reference_data,
    pool,
    record_transaction,
    record_transfer,
    get_all_budgets_status,
    get_category_budget_status,
    set_category_budget,
    create_category_and_reassign,
)
from src.llm_parser import parse_message

def format_idr(amount: Decimal) -> str:
    return f"Rp {amount:,.0f}".replace(",", ".")

class UndoTransactionView(discord.ui.View):
    def __init__(
            self, 
            transaction_id: int,
            suggested_category: str | None = None,
            tx_type: str = "expense",
    ):
        super().__init__(timeout=300)
        self.transaction_id = transaction_id
        self.suggested_category = suggested_category
        self.tx_type = tx_type

        if suggested_category:
            move_btn = discord.ui.Button(
                label=f"Move to '{suggested_category}'",
                style=discord.ButtonStyle.primary,
                emoji="➕",
            )
            move_btn.callback = self.move_category_callback
            self.add_item(move_btn)

    async def move_category_callback(self, interaction: discord.Interaction):
        if interaction.user.id != ALLOWED_USER_ID:
            await interaction.response.send_message(
                "You are not authorized to modify this transaction.", ephemeral=True
            )
            return

        assert self.suggested_category is not None
        updated = await asyncio.to_thread(
            create_category_and_reassign,
            self.transaction_id,
            self.suggested_category,
            self.tx_type,
        )

        for item in self.children:
            if isinstance(item, discord.ui.Button) and item.label and item.label.startswith("Move to "):
                item.disabled = True

        if not updated:
            await interaction.response.edit_message(
                content="⚠️ Transaction was already undone or not found.", view=self
            )
            return

        embed = interaction.message.embeds[0].copy() if interaction.message and interaction.message.embeds else None
        if embed:
            for idx, field in enumerate(embed.fields):
                if field.name == "Category":
                    embed.set_field_at(
                        idx,
                        name="Category",
                        value=f"{updated['category']} *(created)*",
                        inline=True,
                    )
                    break
            await interaction.response.edit_message(embed=embed, view=self)
        else:
            await interaction.response.edit_message(
                content=f"✅ Moved to **{updated['category']}**.", view=self
            )
    
    @discord.ui.button(label="Undo", style=discord.ButtonStyle.secondary, emoji="↩️")
    async def undo_button(
        self, interaction: discord.Interaction, button: discord.ui.Button
    ):
        if interaction.user.id != ALLOWED_USER_ID:
            await interaction.response.send_message(
                "You are not authorized to undo this transaction.", ephemeral=True
            )
            return

        reverted = await asyncio.to_thread(delete_transaction, self.transaction_id)
        button.disabled = True

        if not reverted:
            await interaction.response.edit_message(
                content="⚠️ Transaction was already undone or not found.", view=self
            )
            return

        if reverted["type"] == "transfer":
            desc = (
                f"Reverted transfer of **{format_idr(reverted['amount'])}** "
                f"from **{reverted['account']}** → **{reverted['to_account']}**.\n"
                f"Restored {reverted['account']}: **{format_idr(reverted['restored_balance'])}** | "
                f"{reverted['to_account']}: **{format_idr(reverted['restored_to_balance'])}**"
            )
        else:
            desc = (
                f"Reverted **{format_idr(reverted['amount'])}** on **{reverted['account']}**.\n"
                f"Restored Balance: **{format_idr(reverted['restored_balance'])}**"
            )

        embed = discord.Embed(
            title="↩️ Transaction Undone",
            description=desc,
            color=discord.Color.light_grey(),   
        )
        await interaction.response.edit_message(embed=embed, view=self)

def render_bar(pct: float, length: int = 10) -> str:
    filled = round((pct / 100) * length)
    return "█" * filled + "░" * (length - filled)

class TallyBot(discord.Client):
    def __init__(self):
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents)

    async def on_ready(self):
        assert self.user is not None
        print(f"✅ Tally is online as {self.user} (ID: {self.user.id})")

    async def on_message(self, message: discord.Message):
        if message.author.bot:
            return
        if message.author.id != ALLOWED_USER_ID:
            return
        if message.channel.id != FINANCE_CHANNEL_ID:
            return

        async with message.channel.typing():
            try:
                accounts, categories = await asyncio.to_thread(get_reference_data)
                parsed = await asyncio.to_thread(
                    parse_message, message.content, accounts, categories
                )

                if parsed.intent == "check_balance":
                    balances = await asyncio.to_thread(get_all_balances)
                    total = sum((row["balance"] for row in balances), Decimal("0"))

                    embed = discord.Embed(
                        title="💰 Account Balances",
                        color=discord.Color.blurple(),
                    )

                    for row in balances:
                        embed.add_field(
                            name=f"{row['name']} ({row['account_type']})",
                            value=format_idr(row["balance"]),
                            inline=True,
                        )

                    embed.set_footer(text=f"Total Net Balance: {format_idr(total)}")
                    await message.reply(embed=embed, mention_author=False)
                    return

                if parsed.intent == "check_history":
                    limit = parsed.limit if parsed.limit and parsed.limit > 0 else 5
                    rows = await asyncio.to_thread(get_recent_transactions, limit)

                    if not rows:
                        await message.reply(
                            "📭 No transactions recorded yet.", mention_author=False
                        )
                        return

                    wib = ZoneInfo("Asia/Jakarta")
                    lines: list[str] = []
                    for row in rows:
                        ts = row["created_at"]
                        if ts.tzinfo is None:
                            ts = ts.replace(tzinfo=ZoneInfo("UTC"))
                        date_str = ts.astimezone(wib).strftime("%d %b %H:%M")

                        if row["type"] == "transfer":
                            icon = "🔄"
                            amount_str = format_idr(row["amount"])
                            route = f"{row['account_name']} → {row['to_account_name']}"
                        elif row["type"] == "income":
                            icon = "📈"
                            amount_str = f"+{format_idr(row['amount'])}"
                            route = f"{row['account_name']} • {row['category_name'] or 'Other'}"
                        else:
                            icon = "💸"
                            amount_str = f"-{format_idr(row['amount'])}"
                            route = f"{row['account_name']} • {row['category_name'] or 'Other'}"

                        note_part = f" — *{row['note']}*" if row["note"] else ""
                        lines.append(
                            f"{icon} **#{row['id']}** `{date_str}` | **{amount_str}** ({route}){note_part}"
                        )

                    embed = discord.Embed(
                        title=f" Last {len(rows)} Transactions",
                        description="\n".join(lines),
                        color=discord.Color.blurple(),
                    )
                    await message.reply(embed=embed, mention_author=False)
                    return

                if parsed.intent == "check_summary":
                    now_wib = datetime.now(ZoneInfo("Asia/Jakarta"))
                    target_year = parsed.year or now_wib.year
                    target_month = (
                        parsed.month
                        if parsed.month and 1 <= parsed.month <= 12
                        else now_wib.month
                    )

                    summary = await asyncio.to_thread(
                        get_monthly_summary, target_year, target_month
                    )
                    month_label = f"{calendar.month_name[target_month]} {target_year}"

                    total_inc: Decimal = summary["total_income"]
                    total_exp: Decimal = summary["total_expense"]
                    net: Decimal = summary["net"]
                    net_sign = "+" if net >= 0 else "-"

                    embed = discord.Embed(
                        title=f"📊 Monthly Summary — {month_label}",
                        color=discord.Color.gold() if net >= 0 else discord.Color.orange(),
                    )
                    embed.add_field(
                        name="📈 Income",
                        value=f"+{format_idr(total_inc)}",
                        inline=True,
                    )
                    embed.add_field(
                        name="💸 Expenses",
                        value=f"-{format_idr(total_exp)}",
                        inline=True,
                    )
                    embed.add_field(
                        name="⚖️ Net Cash Flow",
                        value=f"**{net_sign}{format_idr(abs(net))}**",
                        inline=True,
                    )

                    breakdown = summary["breakdown"]
                    if breakdown and total_exp > 0:
                        lines: list[str] = []
                        for row in breakdown:
                            pct = float((row["total"] / total_exp) * 100)
                            bar = render_bar(pct)
                            lines.append(
                                f"`{bar}` **{pct:4.1f}%** — **{row['category']}** "
                                f"({format_idr(row['total'])}, {row['tx_count']}x)"
                            )

                        embed.add_field(
                            name="🗂️ Spending by Category",
                            value="\n".join(lines),
                            inline=False,
                        )

                    else:
                        embed.add_field(
                            name="🗂️ Spending by Category",
                            value="*No expenses recorded for this month.*",
                            inline=False,
                        )

                    await message.reply(embed=embed, mention_author=False)
                    return

                if parsed.intent == "set_budget" and parsed.category and parsed.amount and parsed.amount > 0:
                    status = await asyncio.to_thread(
                        set_category_budget,
                        parsed.category,
                        Decimal(str(parsed.amount)),
                    )
                    rem = status["remaining"]
                    rem_text = (
                        f"**{format_idr(rem)}** remaining"
                        if rem >= 0
                        else f"⚠️ Over by **{format_idr(abs(rem))}**"
                    )
                    embed = discord.Embed(
                        title=f"🔒 Budget Locked — {status['category']}",
                        description=(
                            f"Monthly Limit: **{format_idr(status['limit'])}**\n"
                            f"Spent This Month: **{format_idr(status['spent'])}** ({status['pct_used']:.1f}%)\n"
                            f"Status: {rem_text}"
                        ),
                        color=discord.Color.teal(),
                    )
                    await message.reply(embed=embed, mention_author=False)
                    return

                if parsed.intent == "check_budgets":
                    budgets = await asyncio.to_thread(get_all_budgets_status)
                    if not budgets:
                        await message.reply(
                            "🔓 No category budgets locked yet. Try: `lock budget Food 1.5jt`",
                            mention_author=False,
                        )
                        return

                    balances = await asyncio.to_thread(get_all_balances)
                    total_cash = sum(
                        (row["balance"] for row in balances if row["account_type"] != "credit"),
                        Decimal("0"),
                    )
                    total_locked = sum((b["limit"] for b in budgets), Decimal("0"))
                    unallocated = total_cash - total_locked

                    lines: list[str] = []
                    for b in budgets:
                        clamped_pct = min(b["pct_used"], 100.0)
                        bar = render_bar(clamped_pct)
                        if b["remaining"] >= 0:
                            status_str = f"**{format_idr(b['remaining'])} left**"
                        else:
                            status_str = f"⚠️ **Over by {format_idr(abs(b['remaining']))}**"

                        lines.append(
                            f"**{b['category']}** — {status_str}\n"
                            f"`{bar}` {b['pct_used']:.1f}% ({format_idr(b['spent'])} / {format_idr(b['limit'])})"
                        )

                    embed = discord.Embed(
                        title="🔒 Locked Category Budgets (This Month)",
                        description="\n\n".join(lines),
                        color=discord.Color.blurple(),
                    )
                    embed.set_footer(
                        text=f"Total Locked: {format_idr(total_locked)} | Unallocated Free Balance: {format_idr(unallocated)}"
                    )
                    await message.reply(embed=embed, mention_author=False)
                    return

                if parsed.intent == "create_account" and parsed.account:
                    initial_bal = (
                        Decimal(str(parsed.amount))
                        if parsed.amount and parsed.amount > 0
                        else Decimal("0")
                    )

                    acc = await asyncio.to_thread(
                        create_account,
                        parsed.account,
                        parsed.account_type or "bank",
                        initial_bal,
                    )

                    embed = discord.Embed(
                        title="🏦 Account Created",
                        color=discord.Color.teal(),
                    )

                    embed.add_field(name="Account", value=acc["name"], inline=True)
                    embed.add_field(
                        name="Type", value=acc["account_type"], inline=True
                    )

                    embed.add_field(
                        name="Starting Balance",
                        value=format_idr(acc["balance"]),
                        inline=True,
                    )
                    await message.reply(embed=embed, mention_author=False)
                    return

                if parsed.intent == "create_category" and parsed.category:
                    cat = await asyncio.to_thread(
                        create_category,
                        parsed.category,
                        parsed.tx_type or "expense",
                    )
                    embed = discord.Embed(
                        title="🏷️ Category Created",
                        color=discord.Color.teal(),
                    )
                    embed.add_field(name="Category", value=cat["name"], inline=True)
                    embed.add_field(name="Type", value=cat["type"], inline=True)
                    await message.reply(embed=embed, mention_author=False)
                    return


                if (
                    parsed.intent == "record_transfer"
                    and parsed.amount
                    and parsed.amount > 0
                    and parsed.account
                    and parsed.to_account
                ):
                    result = await asyncio.to_thread(
                        record_transfer,
                        Decimal(str(parsed.amount)),
                        parsed.account,
                        parsed.to_account,
                        parsed.note or f"Transfer {parsed.account} -> {parsed.to_account}",
                        message.content,
                    )
                    embed = discord.Embed(
                        title="🔄 Transfer Recorded",
                        color=discord.Color.blue(),
                    )
                    embed.add_field(
                        name="Amount",
                        value=f"**{format_idr(result['amount'])}**",
                        inline=True,
                    )
                    embed.add_field(
                        name="From",
                        value=f"{result['from_account']}\n({format_idr(result['new_from_balance'])})",
                        inline=True,
                    )
                    embed.add_field(
                        name="To",
                        value=f"{result['to_account']}\n({format_idr(result['new_to_balance'])})",
                        inline=True,
                    )
                    if result["note"]:
                        embed.add_field(name="Note", value=result["note"], inline=False)

                    view = UndoTransactionView(result["transaction_id"])
                    await message.reply(embed=embed, view=view, mention_author=False)
                    return

                if (
                    parsed.intent == "record_transaction"
                    and parsed.tx_type
                    and parsed.amount
                    and parsed.amount > 0
                    and parsed.account
                ):
                    result = await asyncio.to_thread(
                        record_transaction,
                        parsed.tx_type,
                        Decimal(str(parsed.amount)),
                        parsed.account,
                        parsed.category or "Other",
                        parsed.note or message.content[:60],
                        message.content,
                    )

                    is_income = result["type"] == "income"
                    sign = "+" if is_income else "-"

                    color = (
                        discord.Color.green() if is_income else discord.Color.red()
                    )
                    title = (
                        "📈 Income Recorded" if is_income else "💸 Expense Recorded"
                    )

                    embed = discord.Embed(title=title, color=color)
                    embed.add_field(
                        name="Amount",
                        value=f"**{sign}{format_idr(result['amount'])}**",
                        inline=True,
                    )
                    embed.add_field(
                        name="Account", value=result["account"], inline=True
                    )
                    embed.add_field(
                        name="Category", value=result["category"], inline=True
                    )

                    if result["note"]:
                        embed.add_field(
                            name="Note", value=result["note"], inline=False
                        )
                    embed.set_footer(
                        text=f"New {result['account']} Balance: {format_idr(result['new_balance'])}"
                    )

                    if not is_income:
                        budget_status = await asyncio.to_thread(
                            get_category_budget_status, result["category"]
                        )
                        if budget_status:
                            rem = budget_status["remaining"]
                            if rem >= 0:
                                b_text = (
                                    f"**{format_idr(rem)}** left of {format_idr(budget_status['limit'])} "
                                    f"({budget_status['pct_used']:.1f}% used)"
                                )
                            else:
                                b_text = (
                                    f"⚠️ Exceeded {format_idr(budget_status['limit'])} limit by "
                                    f"**{format_idr(abs(rem))}**"
                                )
                            embed.add_field(
                                name=f"🔒 {result['category']} Budget",
                                value=b_text,
                                inline=False,
                            )

                    suggested = None
                    if (
                        result["category"].lower() == "other"
                        and parsed.suggested_category
                        and parsed.suggested_category.strip().lower() != "other"
                        and parsed.suggested_category.strip().lower()
                        not in {c.lower() for c in categories}
                    ):
                        suggested = parsed.suggested_category.strip()

                    view = UndoTransactionView(
                        result["transaction_id"],
                        suggested_category=suggested,
                        tx_type=result["type"],
                    )
                    await message.reply(embed=embed, view=view, mention_author=False)
                    return


                hint = (
                    parsed.reply_hint
                    or "I couldn't catch the amount or account. Try: `lunch 30k from BCA` or `check balances`."
                )

                await message.reply(f"🤔 {hint}", mention_author=False)
            
            except Exception as exc:
                await message.reply(
                    f"❌ Error processing message: `{exc}`", mention_author=False
                )

if __name__ == "__main__":
    bot = TallyBot()
    try:
        bot.run(DISCORD_BOT_TOKEN)
    finally:
        pool.close()
