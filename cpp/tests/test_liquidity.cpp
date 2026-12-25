//Phase 42: liquidity-adjusted VaR and ES
#include <gtest/gtest.h>
#include "qre/risk/liquidity.hpp"

using namespace qre::risk::liquidity;

TEST(Liquidity, SquareRootImpact){
    //$1m of a stock trading $100m a day at 2% daily vol: 1 x 0.02 x sqrt(0.01) x 1m = $2,000, plus 2 bp spread
    EXPECT_NEAR(impact_cost(1e6, 1e8, 0.02, 1.0, 0.0002), 2000.0 + 200.0, 1e-9);
    EXPECT_NEAR(impact_cost(-1e6, 1e8, 0.02, 1.0, 0.0), 2000.0, 1e-9);          //a short is bought back the same way
    //at 10% participation the order is split over days, each slice at sqrt(0.1)
    EXPECT_NEAR(impact_cost(1e8, 1e8, 0.02, 1.0, 0.0, 0.1), 0.02 * std::sqrt(0.1) * 1e8, 1e-6);
    //cost grows like value^1.5
    EXPECT_NEAR(impact_cost(4e6, 1e8, 0.02, 1.0, 0.0) / impact_cost(1e6, 1e8, 0.02, 1.0, 0.0), 8.0, 1e-12);
}

TEST(Liquidity, OnePositionByHand){
    Eigen::VectorXd v(1), adv(1);
    Eigen::MatrixXd cov(1, 1);
    v << 3e7; adv << 1e7; cov << 0.0004;                   //3 days of volume, 2% daily vol
    const auto r = liquidity_risk(v, adv, cov, 0.99, 1.0, 0.0, {0.5});
    const double z = 2.3263478740408408;
    EXPECT_NEAR(r.var, z * 0.02 * 3e7, 1e-3);
    //as fast as the market allows: one day's volume a day, 3 days, at sqrt(1)
    EXPECT_NEAR(r.immediate_cost, 0.02 * 1.0 * 3e7, 1e-3);
    EXPECT_NEAR(impact_cost(3e6, 1e7, 0.02, 1.0, 0.0), 0.02 * std::sqrt(0.3) * 3e6, 1e-6);
    //at 50% of volume: 6 days, holding 30, 25, 20, 15, 10, 5 million
    ASSERT_EQ(r.table.size(), 2u);                         //the rate asked for, and 1 (as fast as possible)
    EXPECT_EQ(r.table[0].days, 6);
    double ss = 0;
    for(double x : {30.0, 25.0, 20.0, 15.0, 10.0, 5.0}) ss += x * x * 1e12 * 0.0004;
    EXPECT_NEAR(r.table[0].var, z * std::sqrt(ss), 1e-3);
    EXPECT_NEAR(r.table[0].cost, 0.02 * std::sqrt(0.5) * 3e7, 1e-3);
}

TEST(Liquidity, SmallPortfoliosPayAlmostNothingAndBigOnesALot){
    Eigen::VectorXd v(2), adv(2);
    Eigen::MatrixXd cov(2, 2);
    v << 6e4, 4e4; adv << 5e9, 2e8; cov << 0.0002, 0.00008, 0.00008, 0.0004;
    const auto small = liquidity_risk(v, adv, cov);
    EXPECT_LT(small.immediate_cost / small.var, 0.02);
    EXPECT_EQ(small.best_days, 1);
    const auto big = liquidity_risk(v * 1e5, adv, cov);      //$10 billion
    EXPECT_GT(big.immediate_cost, 0.5 * big.var);             //selling it as fast as possible costs much of a bad day
    EXPECT_LE(big.les_best, big.les_immediate);
    EXPECT_GE(big.best_days, 20);                              //at least 20 days of the second stock's volume
    for(const auto& row : big.table) EXPECT_GE(row.les, big.les_best - 1e-6);
}

TEST(Liquidity, RejectsBadInput){
    Eigen::VectorXd v(1), adv(1);
    Eigen::MatrixXd cov(1, 1);
    v << 1.0; adv << 0.0; cov << 0.0001;
    EXPECT_THROW(liquidity_risk(v, adv, cov), qre::InvalidInputError);
    adv << 1.0;
    EXPECT_THROW(liquidity_risk(v, adv, cov, 1.0), qre::InvalidInputError);
    EXPECT_THROW(liquidity_risk(v, Eigen::VectorXd::Ones(2), cov), qre::InvalidInputError);
}
