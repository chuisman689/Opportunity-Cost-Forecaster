import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
from typing import List, Dict, Tuple
import math
import random

# Configure page layout
st.set_page_config(
    page_title="Future Value Forecaster",
    layout="wide",
    initial_sidebar_state="expanded"
)

class FinancialCalculator:
    """Core calculation engine for financial projections using debt avalanche method"""
    
    def __init__(self, loans: List[Dict], extra_cash: float, investment_return: float, tax_rate: float = 0.0, inflation_rate: float = 0.0):
        self.loans = sorted(loans, key=lambda x: x['interest_rate'], reverse=True)  # Debt avalanche
        self.extra_cash = extra_cash
        self.investment_return = investment_return / 100  # Convert to decimal
        self.tax_rate = tax_rate / 100  # Convert to decimal
        self.inflation_rate = inflation_rate / 100  # Convert to decimal
        self.after_tax_return = self.investment_return * (1 - self.tax_rate)  # After-tax investment return
        # Real return using exact Fisher formula for precision
        self.real_return = (1 + self.after_tax_return) / (1 + self.inflation_rate) - 1 if self.inflation_rate > 0 else self.after_tax_return
        
    def calculate_scenario(self, loan_allocation_pct: float, years: int = 30) -> Dict:
        """
        Calculate financial projection for a given allocation strategy
        
        Args:
            loan_allocation_pct: Percentage (0-100) of extra cash allocated to loans
            years: Number of years to project
            
        Returns:
            Dictionary with projection results
        """
        months = years * 12
        loan_payment = self.extra_cash * (loan_allocation_pct / 100)
        investment_payment = self.extra_cash * ((100 - loan_allocation_pct) / 100)
        
        # Initialize tracking variables
        remaining_loans = [loan.copy() for loan in self.loans]
        monthly_data = []
        total_investment = 0
        total_interest_avoided = 0
        debt_free_month = None
        
        for month in range(months):
            month_interest_avoided = 0
            remaining_loan_payment = loan_payment
            
            # Apply debt avalanche method - pay highest interest rate first
            for i, loan in enumerate(remaining_loans):
                if loan['balance'] <= 0:
                    continue
                    
                # Calculate minimum payment and interest
                monthly_interest = loan['balance'] * (loan['interest_rate'] / 100 / 12)
                min_payment = loan['minimum_payment']
                
                # Apply minimum payment first
                principal_payment = min_payment - monthly_interest
                loan['balance'] = max(0, loan['balance'] - principal_payment)
                
                # Apply extra payment if available
                if remaining_loan_payment > 0 and loan['balance'] > 0:
                    extra_payment = min(remaining_loan_payment, loan['balance'])
                    loan['balance'] -= extra_payment
                    remaining_loan_payment -= extra_payment
                    month_interest_avoided += extra_payment * (loan['interest_rate'] / 100 / 12)
                
                # Remove loan if paid off
                if loan['balance'] <= 0:
                    remaining_loans[i] = loan.copy()
                    remaining_loans[i]['balance'] = 0
            
            # Check if all loans are paid off
            if all(loan['balance'] <= 0 for loan in remaining_loans) and debt_free_month is None:
                debt_free_month = month + 1
            
            # Calculate investment growth (using after-tax returns)
            if month == 0:
                total_investment = investment_payment
            else:
                total_investment = total_investment * (1 + self.after_tax_return / 12) + investment_payment
            
            total_interest_avoided += month_interest_avoided
            
            # Calculate net worth (investments - remaining debt)
            total_debt = sum(loan['balance'] for loan in remaining_loans)
            net_worth = total_investment - total_debt
            
            # Calculate real (inflation-adjusted) values
            # Use (month + 1) / 12 to align with end-of-month values
            inflation_factor = (1 + self.inflation_rate) ** ((month + 1) / 12) if self.inflation_rate > 0 else 1.0
            real_investment = total_investment / inflation_factor
            real_net_worth = net_worth / inflation_factor
            
            monthly_data.append({
                'month': month + 1,
                'net_worth': net_worth,
                'real_net_worth': real_net_worth,
                'investments': total_investment,
                'real_investments': real_investment,
                'debt': total_debt,
                'interest_avoided': total_interest_avoided
            })
        
        twenty_year_index = min(239, len(monthly_data) - 1)
        return {
            'monthly_data': monthly_data,
            'final_net_worth': monthly_data[-1]['net_worth'],
            'final_real_net_worth': monthly_data[-1]['real_net_worth'],
            'final_investments': monthly_data[-1]['investments'],
            'final_real_investments': monthly_data[-1]['real_investments'],
            'total_interest_avoided': total_interest_avoided,
            'debt_free_month': debt_free_month,
            'twenty_year_net_worth': monthly_data[twenty_year_index]['net_worth'],
            'twenty_year_real_net_worth': monthly_data[twenty_year_index]['real_net_worth'],
            'twenty_year_investments': monthly_data[twenty_year_index]['investments'],
            'twenty_year_real_investments': monthly_data[twenty_year_index]['real_investments']
        }
    
    def monte_carlo_simulation(self, loan_allocation_pct: float, volatility: float, num_simulations: int = 1000, years: int = 30) -> Dict:
        """
        Run Monte Carlo simulation with variable investment returns
        
        Args:
            loan_allocation_pct: Percentage of extra cash allocated to loans
            volatility: Annual volatility (standard deviation) of investment returns
            num_simulations: Number of simulation runs
            years: Number of years to project
            
        Returns:
            Dictionary with simulation results and confidence intervals
        """
        np.random.seed(42)  # For reproducible results
        
        months = years * 12
        loan_payment = self.extra_cash * (loan_allocation_pct / 100)
        investment_payment = self.extra_cash * ((100 - loan_allocation_pct) / 100)
        
        # Store results for all simulations
        simulation_results = []
        twenty_year_net_worths = []
        
        for sim in range(num_simulations):
            # Initialize tracking variables for this simulation
            remaining_loans = [loan.copy() for loan in self.loans]
            monthly_data = []
            total_investment = 0
            total_interest_avoided = 0
            debt_free_month = None
            
            for month in range(months):
                # Generate random monthly return based on annual volatility
                monthly_volatility = volatility / 100 / math.sqrt(12)  # Convert annual to monthly
                random_factor = np.random.normal(1.0, monthly_volatility)
                monthly_return = self.after_tax_return / 12 * random_factor
                
                month_interest_avoided = 0
                remaining_loan_payment = loan_payment
                
                # Apply debt avalanche method - same as deterministic
                for i, loan in enumerate(remaining_loans):
                    if loan['balance'] <= 0:
                        continue
                        
                    monthly_interest = loan['balance'] * (loan['interest_rate'] / 100 / 12)
                    min_payment = loan['minimum_payment']
                    
                    principal_payment = min_payment - monthly_interest
                    loan['balance'] = max(0, loan['balance'] - principal_payment)
                    
                    if remaining_loan_payment > 0 and loan['balance'] > 0:
                        extra_payment = min(remaining_loan_payment, loan['balance'])
                        loan['balance'] -= extra_payment
                        remaining_loan_payment -= extra_payment
                        month_interest_avoided += extra_payment * (loan['interest_rate'] / 100 / 12)
                    
                    if loan['balance'] <= 0:
                        remaining_loans[i] = loan.copy()
                        remaining_loans[i]['balance'] = 0
                
                # Check if all loans are paid off
                if all(loan['balance'] <= 0 for loan in remaining_loans) and debt_free_month is None:
                    debt_free_month = month + 1
                
                # Calculate investment growth with random returns
                if month == 0:
                    total_investment = investment_payment
                else:
                    total_investment = total_investment * (1 + monthly_return) + investment_payment
                
                total_interest_avoided += month_interest_avoided
                
                # Calculate net worth
                total_debt = sum(loan['balance'] for loan in remaining_loans)
                net_worth = total_investment - total_debt
                
                # Calculate real values
                inflation_factor = (1 + self.inflation_rate) ** ((month + 1) / 12) if self.inflation_rate > 0 else 1.0
                real_net_worth = net_worth / inflation_factor
                
                monthly_data.append({
                    'month': month + 1,
                    'net_worth': net_worth,
                    'real_net_worth': real_net_worth,
                    'investments': total_investment,
                    'debt': total_debt
                })
            
            # Store simulation results
            twenty_year_index = min(239, len(monthly_data) - 1)
            twenty_year_net_worths.append(monthly_data[twenty_year_index]['net_worth'])
            simulation_results.append({
                'final_net_worth': monthly_data[-1]['net_worth'],
                'twenty_year_net_worth': monthly_data[twenty_year_index]['net_worth'],
                'debt_free_month': debt_free_month,
                'monthly_data': monthly_data
            })
        
        # Calculate confidence intervals
        net_worth_percentiles = {
            '10th': np.percentile(twenty_year_net_worths, 10),
            '25th': np.percentile(twenty_year_net_worths, 25),
            '50th': np.percentile(twenty_year_net_worths, 50),  # Median
            '75th': np.percentile(twenty_year_net_worths, 75),
            '90th': np.percentile(twenty_year_net_worths, 90)
        }
        
        # Calculate monthly percentiles for charting
        monthly_percentiles = {percentile: [] for percentile in ['10th', '25th', '50th', '75th', '90th']}
        
        for month_idx in range(months):
            month_values = [sim['monthly_data'][month_idx]['net_worth'] for sim in simulation_results]
            monthly_percentiles['10th'].append(np.percentile(month_values, 10))
            monthly_percentiles['25th'].append(np.percentile(month_values, 25))
            monthly_percentiles['50th'].append(np.percentile(month_values, 50))
            monthly_percentiles['75th'].append(np.percentile(month_values, 75))
            monthly_percentiles['90th'].append(np.percentile(month_values, 90))
        
        return {
            'simulation_results': simulation_results,
            'twenty_year_percentiles': net_worth_percentiles,
            'monthly_percentiles': monthly_percentiles,
            'mean_twenty_year': np.mean(twenty_year_net_worths),
            'std_twenty_year': np.std(twenty_year_net_worths),
            'num_simulations': num_simulations
        }

def initialize_session_state():
    """Initialize session state variables"""
    if 'loans' not in st.session_state:
        st.session_state.loans = []
    if 'loan_nickname' not in st.session_state:
        st.session_state.loan_nickname = ""
    if 'loan_balance' not in st.session_state:
        st.session_state.loan_balance = 0.0
    if 'loan_interest_rate' not in st.session_state:
        st.session_state.loan_interest_rate = 0.0
    if 'loan_minimum_payment' not in st.session_state:
        st.session_state.loan_minimum_payment = 0.0

def add_loan():
    """Add a new loan to the session state"""
    if (st.session_state.loan_nickname and 
        st.session_state.loan_balance > 0 and 
        st.session_state.loan_interest_rate > 0 and 
        st.session_state.loan_minimum_payment > 0):
        
        new_loan = {
            'nickname': st.session_state.loan_nickname,
            'balance': st.session_state.loan_balance,
            'interest_rate': st.session_state.loan_interest_rate,
            'minimum_payment': st.session_state.loan_minimum_payment
        }
        st.session_state.loans.append(new_loan)
        
        # Clear input fields
        st.session_state.loan_nickname = ""
        st.session_state.loan_balance = 0.0
        st.session_state.loan_interest_rate = 0.0
        st.session_state.loan_minimum_payment = 0.0
        
        st.rerun()

def remove_loan(index):
    """Remove a loan from the session state"""
    st.session_state.loans.pop(index)
    st.rerun()

def format_currency(amount: float) -> str:
    """Format amount as currency"""
    return f"${amount:,.0f}"

def format_date(months_from_now: int) -> str:
    """Format debt-free date"""
    if months_from_now is None:
        return "Beyond 30 years"
    
    future_date = datetime.now() + timedelta(days=months_from_now * 30)
    return future_date.strftime("%B %Y")

def main():
    """Main application function"""
    
    # Initialize session state
    initialize_session_state()
    
    # App title
    st.title("💰 Future Value Forecaster")
    st.markdown("Compare loan payoff acceleration vs. market investing strategies")
    
    # Sidebar for inputs
    with st.sidebar:
        st.header("📊 Financial Inputs")
        
        # Loan management system
        with st.expander("🏦 Loan Management", expanded=True):
            st.subheader("Add New Loan")
            
            loan_nickname = st.text_input(
                "Loan Nickname",
                key="loan_nickname",
                help="Give your loan a memorable name (e.g., 'Credit Card', 'Car Loan')"
            )
            
            loan_balance = st.number_input(
                "Balance ($)",
                min_value=0.0,
                step=100.0,
                key="loan_balance",
                help="Current outstanding balance on this loan"
            )
            
            loan_interest_rate = st.number_input(
                "Interest Rate (%)",
                min_value=0.0,
                max_value=50.0,
                step=0.1,
                key="loan_interest_rate",
                help="Annual interest rate for this loan"
            )
            
            loan_minimum_payment = st.number_input(
                "Minimum Payment ($)",
                min_value=0.0,
                step=10.0,
                key="loan_minimum_payment",
                help="Required minimum monthly payment"
            )
            
            if st.button("➕ Add Loan", on_click=add_loan):
                pass
            
            # Display existing loans
            if st.session_state.loans:
                st.subheader("Current Loans")
                for i, loan in enumerate(st.session_state.loans):
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.write(f"**{loan['nickname']}**")
                        st.write(f"Balance: {format_currency(loan['balance'])}")
                        st.write(f"Rate: {loan['interest_rate']:.1f}% | Payment: {format_currency(loan['minimum_payment'])}")
                    with col2:
                        if st.button("🗑️", key=f"remove_{i}", help="Remove loan"):
                            remove_loan(i)
                    st.divider()
        
        st.divider()
        
        # Other financial inputs
        extra_cash = st.number_input(
            "Extra Monthly Cash to Allocate ($)",
            min_value=0.0,
            value=500.0,
            step=50.0,
            help="Additional money you can allocate monthly beyond minimum payments"
        )
        
        investment_return = st.number_input(
            "Expected Annual Investment Return (%)",
            min_value=0.0,
            max_value=20.0,
            value=7.0,
            step=0.1,
            help="Expected annual return from market investments (historical S&P 500 average is ~10%)"
        )
        
        tax_rate = st.number_input(
            "Marginal Tax Rate (%)",
            min_value=0.0,
            max_value=50.0,
            value=22.0,
            step=1.0,
            help="Your marginal income tax rate - affects investment returns (e.g., 22% for middle income bracket)"
        )
        
        inflation_rate = st.number_input(
            "Expected Annual Inflation Rate (%)",
            min_value=0.0,
            max_value=10.0,
            value=3.0,
            step=0.1,
            help="Expected annual inflation rate - used to calculate real purchasing power (historical US average ~3%)"
        )
        
        st.divider()
        
        # Monte Carlo simulation settings
        st.subheader("🎲 Monte Carlo Analysis")
        
        enable_monte_carlo = st.checkbox(
            "Enable Monte Carlo Simulation",
            value=False,
            help="Run probabilistic projections to see range of possible outcomes"
        )
        
        if enable_monte_carlo:
            investment_volatility = st.number_input(
                "Investment Return Volatility (%)",
                min_value=0.0,
                max_value=50.0,
                value=15.0,
                step=1.0,
                help="Annual standard deviation of investment returns (historical S&P 500 ~15%)"
            )
            
            num_simulations = st.selectbox(
                "Number of Simulations",
                [100, 500, 1000, 2500],
                index=1,
                help="More simulations provide smoother results but take longer to compute"
            )
        else:
            investment_volatility = 15.0  # Default value
            num_simulations = 500  # Default value
    
    # Main panel
    st.header("📈 Future Value Forecast")
    
    if not st.session_state.loans:
        st.warning("Please add at least one loan in the sidebar to begin your analysis.")
        return
    
    if extra_cash <= 0:
        st.warning("Please enter an amount for extra monthly cash to allocate.")
        return
    
    # Interactive allocation slider
    st.subheader("💡 Strategy Allocation")
    allocation_pct = st.slider(
        "Loan Payoff vs Investing Split",
        min_value=0,
        max_value=100,
        value=50,
        step=5,
        help="0% = All to investing, 100% = All to loan payoff"
    )
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            "Monthly to Loans", 
            format_currency(extra_cash * allocation_pct / 100),
            help="Amount allocated to accelerated loan payments"
        )
    with col2:
        st.metric(
            "Monthly to Investments", 
            format_currency(extra_cash * (100 - allocation_pct) / 100),
            help="Amount allocated to market investments"
        )
    
    st.divider()
    
    # Calculations
    calculator = FinancialCalculator(st.session_state.loans, extra_cash, investment_return, tax_rate, inflation_rate)
    
    # Calculate three scenarios
    custom_strategy = calculator.calculate_scenario(allocation_pct)
    loan_first_strategy = calculator.calculate_scenario(100)
    invest_first_strategy = calculator.calculate_scenario(0)
    
    # Monte Carlo simulation (if enabled)
    monte_carlo_results = None
    if enable_monte_carlo:
        with st.spinner(f"Running {num_simulations} Monte Carlo simulations..."):
            monte_carlo_results = calculator.monte_carlo_simulation(
                allocation_pct, 
                investment_volatility, 
                num_simulations
            )
    
    # Tax impact display
    st.subheader("💼 Tax Impact Analysis")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "Pre-Tax Investment Return",
            f"{investment_return:.1f}%",
            help="Your expected investment return before taxes"
        )
    
    with col2:
        after_tax_return_pct = calculator.after_tax_return * 100
        tax_impact = investment_return - after_tax_return_pct
        st.metric(
            "After-Tax Investment Return",
            f"{after_tax_return_pct:.1f}%",
            delta=f"-{tax_impact:.1f}%" if tax_rate > 0 else "0.0%",
            help="Your investment return after accounting for taxes (assumes taxable account)"
        )
    
    with col3:
        if tax_rate > 0:
            tax_impact_display = f"-{tax_impact:.1f}%"
            tax_help = "Percentage points lost to taxes on investment gains"
        else:
            tax_impact_display = "0.0%"
            tax_help = "No taxes applied - set tax rate above 0% to see impact"
        
        st.metric(
            "Tax Impact",
            tax_impact_display,
            help=tax_help
        )
    
    st.divider()
    
    # Inflation impact display
    st.subheader("📈 Inflation Impact Analysis")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "Nominal Investment Return",
            f"{calculator.after_tax_return * 100:.1f}%",
            help="Investment return after taxes, not adjusted for inflation"
        )
    
    with col2:
        real_return_pct = calculator.real_return * 100
        # Calculate exact inflation impact for consistency with Fisher formula
        inflation_impact = calculator.after_tax_return * 100 - real_return_pct
        st.metric(
            "Real Investment Return",
            f"{real_return_pct:.1f}%",
            delta=f"-{inflation_impact:.1f}%" if inflation_rate > 0 else "0.0%",
            help="Investment return after taxes and inflation - your true purchasing power growth"
        )
    
    with col3:
        if inflation_rate > 0:
            inflation_impact_display = f"-{inflation_impact:.1f}%"
            inflation_help = "Percentage points lost to inflation on real purchasing power"
        else:
            inflation_impact_display = "0.0%"
            inflation_help = "No inflation applied - set inflation rate above 0% to see impact"
        
        st.metric(
            "Inflation Impact",
            inflation_impact_display,
            help=inflation_help
        )
    
    st.divider()
    
    # Monte Carlo results display
    if enable_monte_carlo and monte_carlo_results:
        st.subheader("🎲 Monte Carlo Uncertainty Analysis")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Expected Net Worth (20 Yrs)",
                format_currency(monte_carlo_results['mean_twenty_year']),
                help=f"Average outcome from {monte_carlo_results['num_simulations']} simulations"
            )
        
        with col2:
            st.metric(
                "10th-90th Percentile Range",
                f"{format_currency(monte_carlo_results['twenty_year_percentiles']['10th'])} - {format_currency(monte_carlo_results['twenty_year_percentiles']['90th'])}",
                help="80% of outcomes fall within this range"
            )
        
        with col3:
            confidence_50 = monte_carlo_results['twenty_year_percentiles']['50th']
            confidence_90 = monte_carlo_results['twenty_year_percentiles']['90th']
            upside_potential = ((confidence_90 / confidence_50) - 1) * 100
            st.metric(
                "Upside Potential (90th %ile)",
                f"+{upside_potential:.0f}%",
                help="How much better the 90th percentile outcome is vs. median"
            )
        
        # Probability ranges
        st.write("**Probability Ranges for 20-Year Net Worth:**")
        ranges_col1, ranges_col2, ranges_col3 = st.columns(3)
        
        with ranges_col1:
            st.info(f"**10% chance below:**\n{format_currency(monte_carlo_results['twenty_year_percentiles']['10th'])}")
        
        with ranges_col2:
            st.success(f"**50% chance (median):**\n{format_currency(monte_carlo_results['twenty_year_percentiles']['50th'])}")
        
        with ranges_col3:
            st.info(f"**10% chance above:**\n{format_currency(monte_carlo_results['twenty_year_percentiles']['90th'])}")
        
        st.divider()

    # Key metrics display
    st.subheader("🎯 Key Financial Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Net Worth (20 Yrs, Nominal)",
            format_currency(custom_strategy['twenty_year_net_worth']),
            help="Your net worth (investments minus debt) after 20 years in future dollars"
        )
    
    with col2:
        st.metric(
            "Net Worth (20 Yrs, Real)",
            format_currency(custom_strategy['twenty_year_real_net_worth']),
            delta=f"{format_currency(custom_strategy['twenty_year_real_net_worth'] - custom_strategy['twenty_year_net_worth'])}",
            help="Your net worth after 20 years in today's purchasing power"
        )
    
    with col3:
        st.metric(
            "Future Interest Avoided",
            format_currency(custom_strategy['total_interest_avoided']),
            help="Total interest saved through accelerated loan payments"
        )
    
    with col4:
        st.metric(
            "Debt-Free Date",
            format_date(custom_strategy['debt_free_month']),
            help="When you'll be completely debt-free with this strategy"
        )
    
    st.divider()
    
    # Future value chart
    with st.container():
        st.subheader("📊 Net Worth Projection")
        
        # Chart options
        chart_type = st.radio(
            "Choose projection type:",
            ["Nominal Values", "Real Values (Inflation-Adjusted)", "Both"],
            horizontal=True,
            help="Nominal values show future dollars, real values show today's purchasing power"
        )
        
        # Prepare chart data
        months = list(range(1, 361))  # 30 years
        
        custom_net_worth = [month_data['net_worth'] for month_data in custom_strategy['monthly_data']]
        custom_real_net_worth = [month_data['real_net_worth'] for month_data in custom_strategy['monthly_data']]
        loan_first_net_worth = [month_data['net_worth'] for month_data in loan_first_strategy['monthly_data']]
        loan_first_real_net_worth = [month_data['real_net_worth'] for month_data in loan_first_strategy['monthly_data']]
        invest_first_net_worth = [month_data['net_worth'] for month_data in invest_first_strategy['monthly_data']]
        invest_first_real_net_worth = [month_data['real_net_worth'] for month_data in invest_first_strategy['monthly_data']]
        
        # Create Plotly figure
        fig = go.Figure()
        
        # Add traces based on chart type
        if chart_type in ["Nominal Values", "Both"]:
            suffix = " (Nominal)" if chart_type == "Both" else ""
            
            fig.add_trace(go.Scatter(
                x=months,
                y=custom_net_worth,
                mode='lines',
                name=f'Your Strategy{suffix}',
                line=dict(color='#1f77b4', width=3),
                hovertemplate=f'<b>Your Strategy{suffix}</b><br>Month: %{{x}}<br>Net Worth: $%{{y:,.0f}}<extra></extra>'
            ))
            
            fig.add_trace(go.Scatter(
                x=months,
                y=loan_first_net_worth,
                mode='lines',
                name=f'Pay Off Loans First{suffix}',
                line=dict(color='#ff7f0e', width=2),
                hovertemplate=f'<b>Pay Off Loans First{suffix}</b><br>Month: %{{x}}<br>Net Worth: $%{{y:,.0f}}<extra></extra>'
            ))
            
            fig.add_trace(go.Scatter(
                x=months,
                y=invest_first_net_worth,
                mode='lines',
                name=f'Invest Immediately{suffix}',
                line=dict(color='#2ca02c', width=2),
                hovertemplate=f'<b>Invest Immediately{suffix}</b><br>Month: %{{x}}<br>Net Worth: $%{{y:,.0f}}<extra></extra>'
            ))
        
        if chart_type in ["Real Values (Inflation-Adjusted)", "Both"]:
            suffix = " (Real)" if chart_type == "Both" else ""
            dash_style = "dash" if chart_type == "Both" else "solid"
            
            fig.add_trace(go.Scatter(
                x=months,
                y=custom_real_net_worth,
                mode='lines',
                name=f'Your Strategy{suffix}',
                line=dict(color='#1f77b4', width=3, dash=dash_style),
                hovertemplate=f'<b>Your Strategy{suffix}</b><br>Month: %{{x}}<br>Real Net Worth: $%{{y:,.0f}}<extra></extra>'
            ))
            
            fig.add_trace(go.Scatter(
                x=months,
                y=loan_first_real_net_worth,
                mode='lines',
                name=f'Pay Off Loans First{suffix}',
                line=dict(color='#ff7f0e', width=2, dash=dash_style),
                hovertemplate=f'<b>Pay Off Loans First{suffix}</b><br>Month: %{{x}}<br>Real Net Worth: $%{{y:,.0f}}<extra></extra>'
            ))
            
            fig.add_trace(go.Scatter(
                x=months,
                y=invest_first_real_net_worth,
                mode='lines',
                name=f'Invest Immediately{suffix}',
                line=dict(color='#2ca02c', width=2, dash=dash_style),
                hovertemplate=f'<b>Invest Immediately{suffix}</b><br>Month: %{{x}}<br>Real Net Worth: $%{{y:,.0f}}<extra></extra>'
            ))
        
        # Add Monte Carlo confidence intervals if available
        if enable_monte_carlo and monte_carlo_results:
            # Add confidence bands for uncertainty visualization
            fig.add_trace(go.Scatter(
                x=months,
                y=monte_carlo_results['monthly_percentiles']['90th'],
                mode='lines',
                name='90th Percentile',
                line=dict(color='lightblue', width=1),
                fill=None,
                hovertemplate='<b>90th Percentile</b><br>Month: %{x}<br>Net Worth: $%{y:,.0f}<extra></extra>'
            ))
            
            fig.add_trace(go.Scatter(
                x=months,
                y=monte_carlo_results['monthly_percentiles']['10th'],
                mode='lines',
                name='10th Percentile',
                line=dict(color='lightblue', width=1),
                fill='tonexty',
                fillcolor='rgba(173, 216, 230, 0.3)',
                hovertemplate='<b>10th Percentile</b><br>Month: %{x}<br>Net Worth: $%{y:,.0f}<extra></extra>'
            ))
            
            fig.add_trace(go.Scatter(
                x=months,
                y=monte_carlo_results['monthly_percentiles']['50th'],
                mode='lines',
                name='Median (Monte Carlo)',
                line=dict(color='navy', width=2, dash='dot'),
                hovertemplate='<b>Median Outcome</b><br>Month: %{x}<br>Net Worth: $%{y:,.0f}<extra></extra>'
            ))
        
        # Update layout
        fig.update_layout(
            template='plotly_white',
            title='Net Worth Growth Over Time',
            xaxis_title='Months from Now',
            yaxis_title='Net Worth ($)',
            hovermode='x unified',
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            ),
            height=500
        )
        
        # Format y-axis
        fig.update_layout(yaxis_tickformat='$,.0f')
        
        st.plotly_chart(fig, width='stretch')
    
    st.divider()
    
    # Strategy comparison summary
    st.subheader("📋 Strategy Comparison Summary")
    
    comparison_data = {
        'Strategy': ['Your Custom Strategy', 'Pay Off Loans First', 'Invest Immediately'],
        'Net Worth (20 Yrs, Nominal)': [
            format_currency(custom_strategy['twenty_year_net_worth']),
            format_currency(loan_first_strategy['twenty_year_net_worth']),
            format_currency(invest_first_strategy['twenty_year_net_worth'])
        ],
        'Net Worth (20 Yrs, Real)': [
            format_currency(custom_strategy['twenty_year_real_net_worth']),
            format_currency(loan_first_strategy['twenty_year_real_net_worth']),
            format_currency(invest_first_strategy['twenty_year_real_net_worth'])
        ],
        'Debt-Free Date': [
            format_date(custom_strategy['debt_free_month']),
            format_date(loan_first_strategy['debt_free_month']),
            format_date(invest_first_strategy['debt_free_month'])
        ],
        'Interest Avoided': [
            format_currency(custom_strategy['total_interest_avoided']),
            format_currency(loan_first_strategy['total_interest_avoided']),
            format_currency(invest_first_strategy['total_interest_avoided'])
        ]
    }
    
    df_comparison = pd.DataFrame(comparison_data)
    st.dataframe(df_comparison, width='stretch', hide_index=True)
    
    # Educational note
    st.info(
        "💡 **Time Value of Money, Tax & Inflation Considerations**: This calculator considers that money available today "
        "is worth more than the same amount in the future due to its potential earning capacity. "
        "The 'guaranteed return' from paying off loans is the interest rate you avoid (tax-free), while market "
        "investments offer potentially higher but uncertain returns that are subject to taxation and inflation. "
        "**Nominal values** show future dollars, while **real values** show today's purchasing power after accounting for inflation. "
        "Understanding both perspectives is crucial for long-term financial planning."
    )

if __name__ == "__main__":
    main()
