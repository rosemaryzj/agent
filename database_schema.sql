-- 智能体会话持久化数据库表结构
-- 数据库: chain
-- MySQL 8.0+

USE chain;

-- 会话表
CREATE TABLE IF NOT EXISTS sessions (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    session_id VARCHAR(64) NOT NULL UNIQUE,
    user_id VARCHAR(64) DEFAULT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_active TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    context JSON DEFAULT NULL,
    metadata JSON DEFAULT NULL,
    is_active BOOLEAN DEFAULT TRUE,
    INDEX idx_session_id (session_id),
    INDEX idx_user_id (user_id),
    INDEX idx_last_active (last_active),
    INDEX idx_is_active (is_active)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 消息表
CREATE TABLE IF NOT EXISTS messages (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    message_id VARCHAR(64) DEFAULT NULL,
    session_id VARCHAR(64) NOT NULL,
    role ENUM('user', 'assistant', 'system', 'tool') NOT NULL,
    content TEXT NOT NULL,
    message_type ENUM('text', 'image', 'file', 'structured') DEFAULT 'text',
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    metadata JSON DEFAULT NULL,
    INDEX idx_session_id (session_id),
    INDEX idx_message_id (message_id),
    INDEX idx_role (role),
    INDEX idx_timestamp (timestamp),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 记忆表
CREATE TABLE IF NOT EXISTS memories (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    memory_id VARCHAR(64) NOT NULL UNIQUE,
    session_id VARCHAR(64) NOT NULL,
    content TEXT NOT NULL,
    memory_type ENUM('short_term', 'long_term', 'episodic', 'semantic') NOT NULL,
    importance_score DECIMAL(3,2) DEFAULT 0.50 CHECK (importance_score >= 0.00 AND importance_score <= 1.00),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_accessed TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    access_count INT DEFAULT 0,
    embedding JSON DEFAULT NULL,
    metadata JSON DEFAULT NULL,
    is_active BOOLEAN DEFAULT TRUE,
    INDEX idx_memory_id (memory_id),
    INDEX idx_session_id (session_id),
    INDEX idx_memory_type (memory_type),
    INDEX idx_importance_score (importance_score),
    INDEX idx_created_at (created_at),
    INDEX idx_last_accessed (last_accessed),
    INDEX idx_is_active (is_active),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 会话统计表（可选，用于性能优化）
CREATE TABLE IF NOT EXISTS session_stats (
    session_id VARCHAR(64) PRIMARY KEY,
    message_count INT DEFAULT 0,
    memory_count INT DEFAULT 0,
    total_tokens INT DEFAULT 0,
    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 创建触发器来自动更新统计信息
DELIMITER //

-- 消息插入触发器
CREATE TRIGGER update_message_stats_insert
AFTER INSERT ON messages
FOR EACH ROW
BEGIN
    INSERT INTO session_stats (session_id, message_count) 
    VALUES (NEW.session_id, 1)
    ON DUPLICATE KEY UPDATE 
        message_count = message_count + 1,
        last_updated = CURRENT_TIMESTAMP;
END//

-- 消息删除触发器
CREATE TRIGGER update_message_stats_delete
AFTER DELETE ON messages
FOR EACH ROW
BEGIN
    UPDATE session_stats 
    SET message_count = GREATEST(0, message_count - 1),
        last_updated = CURRENT_TIMESTAMP
    WHERE session_id = OLD.session_id;
END//

-- 记忆插入触发器
CREATE TRIGGER update_memory_stats_insert
AFTER INSERT ON memories
FOR EACH ROW
BEGIN
    INSERT INTO session_stats (session_id, memory_count) 
    VALUES (NEW.session_id, 1)
    ON DUPLICATE KEY UPDATE 
        memory_count = memory_count + 1,
        last_updated = CURRENT_TIMESTAMP;
END//

-- 记忆删除触发器
CREATE TRIGGER update_memory_stats_delete
AFTER DELETE ON memories
FOR EACH ROW
BEGIN
    UPDATE session_stats 
    SET memory_count = GREATEST(0, memory_count - 1),
        last_updated = CURRENT_TIMESTAMP
    WHERE session_id = OLD.session_id;
END//

DELIMITER ;

-- 创建清理过期数据的存储过程
DELIMITER //

CREATE PROCEDURE CleanupExpiredSessions(
    IN retention_days INT DEFAULT 30
)
BEGIN
    DECLARE done INT DEFAULT FALSE;
    DECLARE session_count INT DEFAULT 0;
    
    -- 删除过期的非活跃会话
    DELETE FROM sessions 
    WHERE is_active = FALSE 
      AND last_active < DATE_SUB(NOW(), INTERVAL retention_days DAY);
    
    GET DIAGNOSTICS session_count = ROW_COUNT;
    
    -- 删除孤立的统计记录
    DELETE ss FROM session_stats ss
    LEFT JOIN sessions s ON ss.session_id = s.session_id
    WHERE s.session_id IS NULL;
    
    SELECT CONCAT('清理了 ', session_count, ' 个过期会话') AS result;
END//

DELIMITER ;

-- 创建索引优化查询性能
CREATE INDEX idx_sessions_user_active ON sessions(user_id, is_active, last_active);
CREATE INDEX idx_messages_session_timestamp ON messages(session_id, timestamp);
CREATE INDEX idx_memories_session_type_importance ON memories(session_id, memory_type, importance_score);

-- 插入一些示例数据（可选）
-- INSERT INTO sessions (session_id, user_id) VALUES ('demo_session_001', 'user_001');
-- INSERT INTO messages (session_id, role, content) VALUES ('demo_session_001', 'user', '你好，我想了解Python编程');
-- INSERT INTO messages (session_id, role, content) VALUES ('demo_session_001', 'assistant', '你好！我很乐意帮助你学习Python编程。');

-- 显示表结构
SHOW TABLES;
DESCRIBE sessions;
DESCRIBE messages;
DESCRIBE memories;
DESCRIBE session_stats;