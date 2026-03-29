require "open3"
require_relative "../../lib/format_model"

class ProposerService
  class Error < StandardError; end

  PYTHON = File.expand_path("../../venv/bin/python3", __dir__)
  KAGGLE_BIN = File.expand_path("../../venv/bin/kaggle", __dir__)

  def initialize(competition, logger: Rails.logger)
    @competition = competition
    @logger = logger
  end

  def call
    validate_competition!

    limits = fetch_limits
    feature_space = fetch_feature_space
    submissions = fetch_submissions

    AnalyzePlateau.call(@competition, logger: @logger)

    prompt = PromptBuilder.new(
      competition: @competition,
      limits: limits,
      feature_space: feature_space,
      submissions: submissions
    ).build

    size = prompt.bytesize
    label = size >= 1024 ? "#{(size / 1024.0).round(1)} KB" : "#{size} B"
    puts "[Proposer] Sent prompt (#{label})"

    config, reasoning, summary = invoke_llm(prompt)
    submit_requested = !!config.delete("submit")
    @logger.info("[Proposer] Proposed #{format_model(config)}#{' (submit requested)' if submit_requested}")

    @competition.experiments.create!(
      config: config,
      reasoning: reasoning,
      summary: summary,
      status: "pending",
      submit_requested: submit_requested,
      prompt_version: current_prompt_version
    )
  end

  private

  def validate_competition!
    if @competition.higher_is_better.nil?
      raise Error, "#{@competition.slug}: higher_is_better not set — run rake competitions:create"
    end
  end

  def fetch_limits
    json, status = Open3.capture2(PYTHON, "-m", "solvers.solve", "limits")
    status.success? ? JSON.parse(json.strip) : {}
  end

  def fetch_feature_space
    json, status = Open3.capture2(PYTHON, "-m", "solvers.solve", "feature_space", @competition.slug)
    unless status.success?
      @logger.warn("[Proposer] Python feature_space command failed: #{json.strip}")
      return "{}"
    end
    begin
      JSON.pretty_generate(JSON.parse(json.strip))
    rescue JSON::ParserError => e
      @logger.warn("[Proposer] Feature space JSON parse error: #{e.message}")
      "{}"
    end
  end

  def fetch_submissions
    out, status = Open3.capture2(KAGGLE_BIN, "competitions", "submissions", @competition.slug)
    @logger.warn("[Proposer] Kaggle submissions command failed: #{out.strip}") unless status.success?
    filter_submissions(out.strip)
  end

  def filter_submissions(raw)
    current_ids = @competition.experiments.pluck(:id).map(&:to_s).to_set

    raw.lines.select { |line|
      # Keep header/separator lines and any line not matching the submission filename pattern
      !line.match?(/submission_[a-f0-9]+\.csv/) ||
        current_ids.any? { |id| line.include?(id) }
    }.join
  end

  def current_prompt_version
    template = File.read(PromptBuilder::PROMPT_TEMPLATE_PATH)
    match = template.match(/prompt_version:\s*(\d+)/)
    match ? match[1].to_i : nil
  end

  MAX_LLM_RETRIES = 1

  def invoke_llm(prompt)
    retries = 0
    begin
      raw, status = Open3.capture2(
        "claude", "-p", "--output-format", "text", "--model", "claude-opus-4-6", "--max-turns", "1",
        stdin_data: prompt
      )
      raise Error, "Claude CLI failed (exit #{status.exitstatus}):\n#{raw}" unless status.success?
      @logger.info("[Proposer] Response:\n#{raw}")

      parse_llm_response(raw)
    rescue JSON::ParserError, Error => e
      if retries < MAX_LLM_RETRIES
        retries += 1
        @logger.warn("[Proposer] LLM returned invalid JSON, retrying (#{retries}/#{MAX_LLM_RETRIES}): #{e.message}")
        retry
      end
      raise
    end
  end

  def parse_llm_response(raw)
    first_brace = raw.index("{")
    last_brace = raw.rindex("}")
    raise Error, "Proposer response contained no JSON object:\n#{raw}" unless first_brace && last_brace

    json_str = raw[first_brace..last_brace]
    parsed = JSON.parse(json_str)
    reasoning = parsed.delete("reasoning")
    summary = parsed.delete("summary")
    raise Error, "LLM response missing 'summary' field:\n#{json_str}" if summary.nil? || summary.to_s.strip.empty?
    @logger.warn("[Proposer] LLM response missing 'reasoning' field") if reasoning.nil? || reasoning.to_s.strip.empty?
    [ parsed, reasoning, summary ]
  end
end
