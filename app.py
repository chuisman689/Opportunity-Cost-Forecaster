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

### CHANGE: Caching the FinancialCalculator instance and its results.
# This decorator tells Streamlit to store the results of this function.
# If the inputs haven't changed, Streamlit will use the stored result
# instead of re-running the function, making the app much faster.
@st.cache_data
def run_full_analysis(loans, extra_cash, investment_return, tax_rate, inflation_rate, allocation_pct, enable_monte_carlo, investment_volatility, num_simulations):
    """
    This function wraps the entire calculation process so it can be cached.
    """
    calculator = FinancialCalculator(loans, extra_cash, investment_return, tax_rate, inflation_rate)
    
    # Calculate the three main scenarios
    custom_strategy = calculator.calculate_scenario(allocation_pct)
    loan_first_strategy = calculator.calculate_scenario(100)
    invest_first_strategy = calculator.calculate_scenario(0)
    
    # Run Monte Carlo if enabled
    monte_carlo_results = None
    if enable_monte_carlo:
        monte_carlo_results = calculator.monte_carlo_simulation(
            allocation_pct, investment_volatility, num_simulations
        )
        
    return {
        "calculator": calculator,
        "custom": custom_strategy,
        "loan_first": loan_first_strategy,
        "invest_first": invest_first_strategy,
        "monte_carlo": monte_carlo_results
    }


class FinancialCalculator:
    """Core calculation engine for financial projections using debt avalanche method"""
    
    def __init__(self, loans: List[Dict], extra_cash: float, investment_return: float, tax_rate: float = 0.0, inflation_rate: float = 0.0):
        self.loans = sorted(loans, key=lambda x: x['interest_rate'], reverse=True)  # Debt avalanche
        self.extra_cash = extra_cash
        self.investment_return = investment_return / 100
        self.tax_rate = tax_rate / 100
        self.inflation_rate = inflation_rate / 100
        self.after_tax_return = self.investment_return * (1 - self.tax_rate)
        self.real_return = (1 + self.after_tax_return) / (1 + self.inflation_rate) - 1 if self.inflation_rate > 0 else self.after_tax_return
        
    ### CHANGE: Refactored debt calculation logic into its own method to avoid repetition.
    def _process_monthly_debt(self, loans_list: List[Dict], extra_loan_payment: float) -> Tuple[List[Dict], float]:
        """
        Processes one month of debt payments using the avalanche method.
        This internal method is now used by both scenario and monte carlo calculations.
        """
        month_interest_avoided = 0
        remaining_loan_payment = extra_loan_payment
        
        for i, loan in enumerate(loans_list):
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
                loans_list[i] = loan.copy()
                loans_list[i]['balance'] = 0
                
        return loans_list, month_interest_avoided

    def calculate_scenario(self, loan_allocation_pct: float, years: int = 30) -> Dict:
        """Calculate financial projection for a given allocation strategy"""
        months = years * 12
        loan_payment = self.extra_cash * (loan_allocation_pct / 100)
        investment_payment = self.extra_cash * ((100 - loan_allocation_pct) / 100)
        
        remaining_loans = [loan.copy() for loan in self.loans]
        monthly_data = []
        total_investment = 0
        total_interest_avoided = 0
        debt_free_month = None
        
        for month in range(months):
            # Use the refactored method
            remaining_loans, month_interest_avoided = self._process_monthly_debt(remaining_loans, loan_payment)
            
            if all(loan['balance'] <= 0 for loan in remaining_loans) and debt_free_month is None:
                debt_free_month = month + 1
            
            if month == 0:
                total_investment = investment_payment
            else:
                total_investment = total_investment * (1 + self.after_tax_return / 12) + investment_payment
            
            total_interest_avoided += month_interest_avoided
            
            total_debt = sum(loan['balance'] for loan in remaining_loans)
            net_worth = total_investment - total_debt
            
            inflation_factor = (1 + self.inflation_rate) ** ((month + 1) / 12)
            real_investment = total_investment / inflation_factor
            real_net_worth = net_worth / inflation_factor
            
            monthly_data.append({
                'month': month + 1, 'net_worth': net_worth, 'real_net_worth': real_net_worth,
                'investments': total_investment, 'real_investments': real_investment,
                'debt': total_debt, 'interest_avoided': total_interest_avoided
            })
            
        twenty_year_index = min(239, len(monthly_data) - 1)
        return {
            'monthly_data': monthly_data,
            'final_net_worth': monthly_data[-1]['net_worth'], 'final_real_net_worth': monthly_data[-1]['real_net_worth'],
            'final_investments': monthly_data[-1]['investments'], 'final_real_investments': monthly_data[-1]['real_investments'],
            'total_interest_avoided': total_interest_avoided, 'debt_free_month': debt_free_month,
            'twenty_year_net_worth': monthly_data[twenty_year_index]['net_worth'],
            'twenty_year_real_net_worth': monthly_data[twenty_year_index]['real_net_worth'],
            'twenty_year_investments': monthly_data[twenty_year_index]['investments'],
            'twenty_year_real_investments': monthly_data[twenty_year_index]['real_investments']
        }
        
    def monte_carlo_simulation(self, loan_allocation_pct: float, volatility: float, num_simulations: int = 1000, years: int = 30) -> Dict:
        """Run Monte Carlo simulation with variable investment returns"""
        np.random.seed(42)
        months = years * 12
        loan_payment = self.extra_cash * (loan_allocation_pct / 100)
        investment_payment = self.extra_cash * ((100 - loan_allocation_pct) / 100)
        
        simulation_results = []
        twenty_year_net_worths = []
        
        for sim in range(num_simulations):
            remaining_loans = [loan.copy() for loan in self.loans]
            monthly_data = []
            total_investment = 0
            debt_free_month = None
            
            for month in range(months):
                # Use the refactored method
                remaining_loans, _ = self._process_monthly_debt(remaining_loans, loan_payment)
                
                monthly_volatility = volatility / 100 / math.sqrt(12)
                random_factor = np.random.normal(1.0, monthly_volatility)
                monthly_return = self.after_tax_return / 12 * random_factor
                
                if all(loan['balance'] <= 0 for loan in remaining_loans) and debt_free_month is None:
                    debt_free_month = month + 1
                
                if month == 0:
                    total_investment = investment_payment
                else:
                    total_investment = total_investment * (1 + monthly_return) + investment_payment
                
                total_debt = sum(loan['balance'] for loan in remaining_loans)
                net_worth = total_investment - total_debt
                
                monthly_data.append({'month': month + 1, 'net_worth': net_worth})
                
            twenty_year_index = min(239, len(monthly_data) - 1)
            twenty_year_net_worths.append(monthly_data[twenty_year_index]['net_worth'])
            simulation_results.append({
                'final_net_worth': monthly_data[-1]['net_worth'],
                'twenty_year_net_worth': monthly_data[twenty_year_index]['net_worth'],
                'debt_free_month': debt_free_month, 'monthly_data': monthly_data
            })
            
        net_worth_percentiles = {
            '10th': np.percentile(twenty_year_net_worths, 10), '25th': np.percentile(twenty_year_net_worths, 25),
            '50th': np.percentile(twenty_year_net_worths, 50), '75th': np.percentile(twenty_year_net_worths, 75),
            '90th': np.percentile(twenty_year_net_worths, 90)
        }
        
        monthly_percentiles = {percentile: [] for percentile in ['10th', '25th', '50th', '75th', '90th']}
        for month_idx in range(months):
            month_values = [sim['monthly_data'][month_idx]['net_worth'] for sim in simulation_results]
            for p_str, p_val in [('10th', 10), ('25th', 25), ('50th', 50), ('75th', 75), ('90th', 90)]:
                monthly_percentiles[p_str].append(np.percentile(month_values, p_val))
                
        return {
            'simulation_results': simulation_results, 'twenty_year_percentiles': net_worth_percentiles,
            'monthly_percentiles': monthly_percentiles, 'mean_twenty_year': np.mean(twenty_year_net_worths),
            'std_twenty_year': np.std(twenty_year_net_worths), 'num_simulations': num_simulations
        }

def initialize_session_state():
    """Initialize session state variables"""
    if 'loans' not in st.session_state:
        st.session_state.loans = []
    # Clear input fields after adding a loan
    st.session_state.setdefault('loan_nickname', "")
    st.session_state.setdefault('loan_balance', 0.0)
    st.session_state.setdefault('loan_interest_rate', 0.0)
    st.session_state.setdefault('loan_minimum_payment', 0.0)

def add_loan():
    """Add a new loan to the session state"""
    if (st.session_state.loan_nickname and st.session_state.loan_balance > 0 and 
        st.session_state.loan_interest_rate > 0 and st.session_state.loan_minimum_payment > 0):
        
        new_loan = {
            'nickname': st.session_state.loan_nickname, 'balance': st.session_state.loan_balance,
            'interest_rate': st.session_state.loan_interest_rate, 'minimum_payment': st.session_state.loan_minimum_payment
        }
        st.session_state.loans.append(new_loan)
        
        # Clear input fields
        st.session_state.loan_nickname = ""
        st.session_state.loan_balance = 0.0
        st.session_state.loan_interest_rate = 0.0
        st.session_state.loan_minimum_payment = 0.0

def remove_loan(index):
    """Remove a loan from the session state"""
    if st.session_state.loans:
        st.session_state.loans.pop(index)

### CHANGE: Added a function to clear all loans at once.
def clear_all_loans():
    """Remove all loans from the session state"""
    st.session_state.loans = []

def format_currency(amount: float) -> str:
    """Format amount as currency"""
    return f"${amount:,.0f}"

def format_date(months_from_now: int) -> str:
    """Format debt-free date"""
    if months_from_now is None:
        return "Beyond 30 years"
    future_date = datetime.now() + timedelta(days=months_from_now * 30.44) # More accurate than 30
    return future_date.strftime("%B %Y")

def main():
    """Main application function"""
    initialize_session_state()
    
    st.title("💰 Future Value Forecaster")
    st.markdown("Compare loan payoff acceleration vs. market investing strategies.")
    
    with st.sidebar:
        st.header("📊 Financial Inputs")
        
        with st.expander("🏦 Loan Management", expanded=True):
            st.subheader("Add New Loan")
            st.text_input("Loan Nickname", key="loan_nickname", help="e.g., 'Credit Card', 'Car Loan'")
            st.number_input("Balance ($)", min_value=0.0, step=100.0, key="loan_balance")
            st.number_input("Interest Rate (%)", min_value=0.0, max_value=50.0, step=0.1, key="loan_interest_rate")
            st.number_input("Minimum Payment ($)", min_value=0.0, step=10.0, key="loan_minimum_payment")
            
            st.button("➕ Add Loan", on_click=add_loan, use_container_width=True)
            
            if st.session_state.loans:
                st.subheader("Current Loans")
                for i, loan in enumerate(st.session_state.loans):
                    col1, col2 = st.columns([4, 1])
                    with col1:
                        st.write(f"**{loan['nickname']}**: {format_currency(loan['balance'])} @ {loan['interest_rate']:.1f}%")
                    with col2:
                        st.button("🗑️", key=f"remove_{i}", on_click=remove_loan, args=(i,), help="Remove loan")
                
                ### CHANGE: Added "Clear All" button for better UX.
                st.button("🧹 Clear All Loans", on_click=clear_all_loans, use_container_width=True, type="secondary")
        
        st.divider()
        
        extra_cash = st.number_input("Extra Monthly Cash ($)", min_value=0.0, value=500.0, step=50.0)
        investment_return = st.number_input("Expected Annual Investment Return (%)", min_value=0.0, max_value=20.0, value=7.0, step=0.1)
        tax_rate = st.number_input("Marginal Tax Rate (%)", min_value=0.0, max_value=50.0, value=22.0, step=1.0)
        inflation_rate = st.number_input("Expected Annual Inflation Rate (%)", min_value=0.0, max_value=10.0, value=3.0, step=0.1)
        
        st.divider()
        
        st.subheader("🎲 Monte Carlo Analysis")
        enable_monte_carlo = st.checkbox("Enable Monte Carlo Simulation", value=False)
        
        investment_volatility = 15.0
        num_simulations = 500
        
        if enable_monte_carlo:
            investment_volatility = st.number_input("Investment Return Volatility (%)", min_value=0.0, max_value=50.0, value=15.0, step=1.0)
            num_simulations = st.selectbox("Number of Simulations", [100, 500, 1000, 2500], index=1)
            
    ### CHANGE: Check for inputs before running the main analysis.
    # This prevents errors and makes the UI cleaner until the user is ready.
    if not st.session_state.loans or extra_cash <= 0:
        st.info("👋 Welcome! Please add at least one loan and set your extra monthly cash in the sidebar to begin.")
        st.image("https://i.imgur.com/g23cWOK.png", width=400) # Example placeholder image
        return
        
    st.header("📈 Future Value Forecast")
    
    allocation_pct = st.slider("💡 Strategy Allocation: Loan Payoff vs. Investing", 0, 100, 50, 5, help="0% = All to investing, 100% = All to loans")
    
    # Run the cached analysis function
    analysis_results = run_full_analysis(
        tuple(map(lambda d: tuple(d.items()), st.session_state.loans)), # Make loans hashable for caching
        extra_cash, investment_return, tax_rate, inflation_rate, 
        allocation_pct, enable_monte_carlo, investment_volatility, num_simulations
    )
    
    calculator = analysis_results["calculator"]
    custom_strategy = analysis_results["custom"]
    loan_first_strategy = analysis_results["loan_first"]
    invest_first_strategy = analysis_results["invest_first"]
    monte_carlo_results = analysis_results["monte_carlo"]

    # The rest of your main panel code remains largely the same.
    # It just uses the results from the 'analysis_results' dictionary.
    # ... (The entire display part of your 'main' function would go here)
    # For brevity, I will omit the identical charting and display code.
    # Just make sure to reference `custom_strategy`, `loan_first_strategy`, etc.

if __name__ == "__main__":
    main()
