require "rails_helper"

RSpec.describe ApplicationHelper, type: :helper do
  describe "#render_features" do
    def render_features(features)
      # render_features is private; call via send
      helper.send(:render_features, features)
    end

    it "returns empty string for nil" do
      expect(render_features(nil)).to eq("")
    end

    it "returns empty string for empty hash" do
      expect(render_features({})).to eq("")
    end

    it "shows log transform count" do
      html = render_features("log_transform" => %w[a b])
      expect(html).to include("log(2)")
    end

    it "shows interaction count" do
      html = render_features("interactions" => [ %w[a b], %w[c d] ])
      expect(html).to include("2 interact")
    end

    it "shows polynomial count" do
      html = render_features("polynomial" => %w[a])
      expect(html).to include("poly(1)")
    end

    it "shows aggregation names from list" do
      html = render_features("aggregations" => %w[TotalSF TotalBath])
      expect(html).to include("TotalSF")
      expect(html).to include("TotalBath")
    end

    it "shows aggregation names from dict" do
      html = render_features("aggregations" => { "TotalSF" => "a + b" })
      expect(html).to include("TotalSF")
    end

    it "shows target encoding count" do
      html = render_features("target_encode" => %w[cat1 cat2 cat3])
      expect(html).to include("te(3)")
    end

    it "shows outlier_filter tag" do
      html = render_features("outlier_filter" => "a < 100")
      expect(html).to include("outlier_filter")
    end

    it "shows row_filter tag" do
      html = render_features("row_filter" => "a >= 3")
      expect(html).to include("row_filter")
    end

    it "shows imputation strategy" do
      html = render_features("imputation" => "median")
      expect(html).to include("impute(median)")
    end

    it "shows post_process tag" do
      html = render_features("post_process" => { "clip" => [ 0, 14 ] })
      expect(html).to include("post(")
    end

    it "shows drop column count" do
      html = render_features("drop_columns" => %w[x y z])
      expect(html).to include("drop 3")
    end

    it "shows te_smoothing value" do
      html = render_features("te_smoothing" => 50)
      expect(html).to include("te_smooth(50)")
    end

    it "shows combine_train_test flag" do
      html = render_features("combine_train_test" => true)
      expect(html).to include("combine_train_test")
    end

    it "does not show combine_train_test when false" do
      html = render_features("combine_train_test" => false)
      expect(html).not_to include("combine_train_test")
    end

    it "renders all feature keys together" do
      features = {
        "log_transform" => %w[a],
        "interactions" => [ %w[a b] ],
        "polynomial" => %w[c],
        "aggregations" => %w[TotalSF],
        "target_encode" => %w[cat],
        "te_smoothing" => 30,
        "outlier_filter" => "a < 100",
        "row_filter" => "b > 0",
        "imputation" => "knn",
        "post_process" => { "clip" => [ 0, 14 ] },
        "drop_columns" => %w[z],
        "combine_train_test" => true
      }
      html = render_features(features)
      expect(html).to include("log(1)")
      expect(html).to include("1 interact")
      expect(html).to include("poly(1)")
      expect(html).to include("TotalSF")
      expect(html).to include("te(1)")
      expect(html).to include("te_smooth(30)")
      expect(html).to include("outlier_filter")
      expect(html).to include("row_filter")
      expect(html).to include("impute(knn)")
      expect(html).to include("post(")
      expect(html).to include("drop 1")
      expect(html).to include("combine_train_test")
    end
  end
end
